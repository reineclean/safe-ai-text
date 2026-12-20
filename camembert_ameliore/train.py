"""
SAFE-AI — Fine-tuning de CamemBERT pour la classification du niveau d'urgence textuelle.

Entrées :
    dataset_urgence_etendu.csv  (colonnes : texte, label de 1 à 5), découpé en
                                entraînement 70 % / validation 15 % / test 15 % ;
    dataset_complement.csv      (mêmes colonnes, facultatif) : phrases ajoutées UNIQUEMENT à
                                l'entraînement, après le découpage. Les phrases de validation et
                                de test restent donc toujours les mêmes, et les comparaisons honnêtes.
Sorties :
    modele_sauvegarde/          modèle et tokenizer entraînés (utilisés par predict_text.py) ;
    evaluation_test.json        métriques sur le jeu de test.

Utilisation :
    python train.py [--lr 4e-5] [--epochs 20] [--sans-complement]
"""

import argparse
import inspect
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# -------------------------
# Configuration
# -------------------------
SEED = 42
MODEL_NAME = "camembert-base"
CSV_PATH = "dataset_urgence_etendu.csv"
COMPLEMENT_PATH = "dataset_complement.csv"
OUTPUT_DIR = "./resultats_entrainement"  # sauvegardes intermédiaires, effaçables après l'entraînement
MODEL_DIR = "./modele_sauvegarde"
MAX_LENGTH = 128
# Réglages d'origine : 8 époques, taux 2e-5, patience 2. Le modèle s'arrêtait alors avant d'avoir
# vraiment appris (il donnait environ 20 % à chacun des 5 niveaux, autant qu'au hasard).
EPOCHS = 20
BATCH_SIZE = 8
LEARNING_RATE = 4e-5
WARMUP_RATIO = 0.1
PATIENCE = 4
LABELS = [0, 1, 2, 3, 4]  # niveaux 1 à 5 du CSV, décalés de 1 pour Hugging Face


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------------
# Données
# -------------------------
def load_labeled_csv(path: str) -> pd.DataFrame:
    """Lit un CSV (colonnes texte, label), le nettoie et retire les doublons."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier introuvable : {path}. Placez le CSV à la racine du projet.")

    df = pd.read_csv(path, encoding="utf-8-sig")
    if not {"texte", "label"}.issubset(df.columns):
        raise ValueError(f"{path} doit contenir au minimum les colonnes 'texte' et 'label'.")

    df = df[["texte", "label"]].dropna()
    df["texte"] = df["texte"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna()
    df = df[df["texte"] != ""]
    df["label"] = df["label"].astype(int)

    if not df["label"].isin([1, 2, 3, 4, 5]).all():
        raise ValueError(f"{path} : les labels doivent être compris entre 1 et 5.")

    return df.drop_duplicates(subset=["texte"]).reset_index(drop=True)


def sentence_key(texte: str) -> str:
    """Forme simplifiée d'une phrase, pour repérer les doublons malgré la ponctuation ou les majuscules."""
    return " ".join("".join(c if c.isalnum() else " " for c in texte.lower()).split())


def prepare_splits(use_complement: bool = True):
    """Retourne (train_df, validation_df, test_df), avec une colonne 'labels' de 0 à 4."""
    df = load_labeled_csv(CSV_PATH)

    counts = df["label"].value_counts().sort_index()
    print("\nRépartition du dataset :")
    print(counts)

    if set(counts.index) != {1, 2, 3, 4, 5}:
        raise ValueError("Chaque classe de 1 à 5 doit être présente.")
    if counts.min() < 10:
        raise ValueError(
            "Il faut au moins 10 exemples par classe pour réaliser "
            "cette séparation stratifiée. Ajoutez des données."
        )

    # Hugging Face attend des indices commençant à zéro.
    df["labels"] = df["label"] - 1
    df = df[["texte", "labels"]]

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        stratify=df["labels"],
    )
    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_df["labels"],
    )

    # Le complément ne s'ajoute qu'APRÈS le découpage : validation et test restent identiques.
    if use_complement and os.path.isfile(COMPLEMENT_PATH):
        complement = load_labeled_csv(COMPLEMENT_PATH)
        # Aucune phrase du dataset principal (donc de validation ou de test) n'est reprise.
        deja_vues = complement["texte"].map(sentence_key).isin(set(df["texte"].map(sentence_key)))
        if deja_vues.any():
            print(f"{int(deja_vues.sum())} phrase(s) du complément retirée(s) : déjà présentes dans {CSV_PATH}.")
        complement = complement[~deja_vues].copy()
        complement["labels"] = complement["label"] - 1
        complement = complement[["texte", "labels"]]
        print(f"\nComplément : {len(complement)} phrases ajoutées à l'entraînement "
              f"(répartition {complement['labels'].add(1).value_counts().sort_index().to_dict()}).")
        train_df = pd.concat([train_df, complement]).sample(frac=1, random_state=SEED)

    print("\nTaille des ensembles :")
    print(f"Entraînement : {len(train_df)}")
    print(f"Validation   : {len(validation_df)}")
    print(f"Test         : {len(test_df)}")
    return train_df, validation_df, test_df


# -------------------------
# Entraînement
# -------------------------
def compute_metrics(eval_pred):
    """Calcule les métriques utilisées pendant la validation."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=LABELS, average="macro", zero_division=0,
    )
    # Recall de la classe 5 du CSV, donc de l'indice 4 du modèle.
    _, recall_by_class, _, _ = precision_recall_fscore_support(
        labels, predictions, labels=LABELS, average=None, zero_division=0,
    )

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "recall_urgence_5": recall_by_class[4],
    }


def build_trainer(model, training_args, train_dataset, eval_dataset, tokenizer, data_collator):
    """Instancie Trainer en restant compatible avec différentes versions de transformers."""
    trainer_params = inspect.signature(Trainer.__init__).parameters
    extra_kwargs = {}
    if "processing_class" in trainer_params:
        extra_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        extra_kwargs["tokenizer"] = tokenizer

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE)],
        **extra_kwargs,
    )


def main():
    parser = argparse.ArgumentParser(description="Entraînement de CamemBERT pour SAFE-AI.")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE,
                        help=f"taux d'apprentissage (défaut : {LEARNING_RATE})")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help=f"nombre maximum d'époques (défaut : {EPOCHS}, arrêt anticipé possible)")
    parser.add_argument("--sans-complement", action="store_true",
                        help=f"n'utilise pas {COMPLEMENT_PATH}, même s'il existe")
    args = parser.parse_args()

    set_seed(SEED)

    # 1. Données
    train_df, validation_df, test_df = prepare_splits(use_complement=not args.sans_complement)

    # 2. Tokenisation
    print(f"\nChargement du tokenizer {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_function(batch):
        return tokenizer(batch["texte"], truncation=True, max_length=MAX_LENGTH)

    def to_dataset(frame):
        return Dataset.from_pandas(frame.reset_index(drop=True), preserve_index=False).map(
            tokenize_function, batched=True
        )

    train_dataset = to_dataset(train_df)
    validation_dataset = to_dataset(validation_df)
    test_dataset = to_dataset(test_df)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 3. Modèle CamemBERT
    id2label = {index: f"urgence_{index + 1}" for index in LABELS}
    label2id = {name: index for index, name in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    # 4. Paramètres d'entraînement
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=args.lr,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=args.epochs,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_strategy="epoch",
        save_total_limit=1,  # garde seulement le meilleur et le dernier (chaque sauvegarde pèse 440 Mo)
        report_to="none",
        seed=SEED,
        fp16=torch.cuda.is_available(),
    )

    trainer = build_trainer(
        model=model,
        training_args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # 5. Entraînement
    print("\nDébut du fine-tuning...")
    trainer.train()

    # 6. Évaluation finale sur le jeu de test
    print("\nÉvaluation finale sur les données de test...")
    test_results = trainer.predict(test_dataset)
    predictions = np.argmax(test_results.predictions, axis=-1)
    true_labels = test_results.label_ids

    print("\nRapport de classification :")
    print(classification_report(
        true_labels,
        predictions,
        labels=LABELS,
        target_names=[f"Urgence {index + 1}" for index in LABELS],
        zero_division=0,
    ))
    print("Matrice de confusion (lignes = vraies classes, colonnes = prédictions) :")
    print(confusion_matrix(true_labels, predictions, labels=LABELS))

    # 7. Sauvegardes
    os.makedirs(MODEL_DIR, exist_ok=True)
    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    results_to_save = {
        key: float(value)
        for key, value in test_results.metrics.items()
        if isinstance(value, (int, float, np.integer, np.floating))
    }
    with open("evaluation_test.json", "w", encoding="utf-8") as file:
        json.dump(results_to_save, file, ensure_ascii=False, indent=2)

    print(f"\nModèle sauvegardé dans : {MODEL_DIR}")
    print("Métriques sauvegardées dans : evaluation_test.json")
    print(f"Les sauvegardes intermédiaires de {OUTPUT_DIR} peuvent être supprimées.")
    print("\nEntraînement terminé.")


if __name__ == "__main__":
    main()
