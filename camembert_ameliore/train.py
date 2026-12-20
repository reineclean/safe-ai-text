"""
SAFE-AI — Fine-tuning de CamemBERT pour la classification du niveau d'urgence textuelle.

Entrée : dataset_urgence_etendu.csv (colonnes : texte, label)
Labels du CSV : 1 à 5
Labels Hugging Face : 0 à 4
Sorties : modele_sauvegarde/ et evaluation_test.json
"""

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
# 1. Configuration
# -------------------------
SEED = 42
MODEL_NAME = "camembert-base"
CSV_PATH = "dataset_urgence_etendu.csv"
OUTPUT_DIR = "./resultats_entrainement"
MODEL_DIR = "./modele_sauvegarde"
MAX_LENGTH = 128
EPOCHS = 8
BATCH_SIZE = 8
LEARNING_RATE = 2e-5

LABEL_NAMES = {
    0: "faible",
    1: "faible_a_modere",
    2: "modere_a_preoccupant",
    3: "eleve",
    4: "critique",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(eval_pred):
    """Calcule les métriques utilisées pendant la validation."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=[0, 1, 2, 3, 4],
        average="macro",
        zero_division=0,
    )

    # Recall de la classe 5 du CSV, donc de l'indice 4 du modèle.
    _, recall_by_class, _, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=[0, 1, 2, 3, 4],
        average=None,
        zero_division=0,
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
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        **extra_kwargs,
    )


def main():
    set_seed(SEED)

    # -------------------------
    # 2. Charger et contrôler le CSV
    # -------------------------
    if not os.path.isfile(CSV_PATH):
        raise FileNotFoundError(
            f"Fichier introuvable : {CSV_PATH}. "
            "Placez le CSV à la racine du projet."
        )

    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")

    required_columns = {"texte", "label"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Le CSV doit contenir exactement au minimum les colonnes "
            "'texte' et 'label'."
        )

    df = df[["texte", "label"]].dropna()
    df["texte"] = df["texte"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna()
    df = df[df["texte"] != ""]
    df["label"] = df["label"].astype(int)

    if not df["label"].isin([1, 2, 3, 4, 5]).all():
        raise ValueError("Les labels doivent être compris entre 1 et 5.")

    df = df.drop_duplicates(subset=["texte"]).reset_index(drop=True)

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

    # -------------------------
    # 3. Séparation train / validation / test
    # -------------------------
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

    print("\nTaille des ensembles :")
    print(f"Entraînement : {len(train_df)}")
    print(f"Validation   : {len(validation_df)}")
    print(f"Test         : {len(test_df)}")

    # -------------------------
    # 4. Tokenisation
    # -------------------------
    print(f"\nChargement du tokenizer {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_function(batch):
        return tokenizer(
            batch["texte"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    train_dataset = Dataset.from_pandas(
        train_df.reset_index(drop=True), preserve_index=False
    ).map(tokenize_function, batched=True)
    validation_dataset = Dataset.from_pandas(
        validation_df.reset_index(drop=True), preserve_index=False
    ).map(tokenize_function, batched=True)
    test_dataset = Dataset.from_pandas(
        test_df.reset_index(drop=True), preserve_index=False
    ).map(tokenize_function, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # -------------------------
    # 5. Charger CamemBERT
    # -------------------------
    id2label = {
        0: "urgence_1",
        1: "urgence_2",
        2: "urgence_3",
        3: "urgence_4",
        4: "urgence_5",
    }
    label2id = {name: index for index, name in id2label.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=5,
        id2label=id2label,
        label2id=label2id,
    )

    # -------------------------
    # 6. Paramètres d'entraînement
    # -------------------------
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_strategy="epoch",
        save_total_limit=2,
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

    # -------------------------
    # 7. Entraînement
    # -------------------------
    print("\nDébut du fine-tuning...")
    trainer.train()

    # -------------------------
    # 8. Évaluation finale sur le jeu de test
    # -------------------------
    print("\nÉvaluation finale sur les données de test...")
    test_results = trainer.predict(test_dataset)
    predictions = np.argmax(test_results.predictions, axis=-1)
    true_labels = test_results.label_ids

    print("\nRapport de classification :")
    report = classification_report(
        true_labels,
        predictions,
        labels=[0, 1, 2, 3, 4],
        target_names=[
            "Urgence 1",
            "Urgence 2",
            "Urgence 3",
            "Urgence 4",
            "Urgence 5",
        ],
        zero_division=0,
    )
    print(report)

    print("Matrice de confusion (lignes = vraies classes, colonnes = prédictions) :")
    print(confusion_matrix(true_labels, predictions, labels=[0, 1, 2, 3, 4]))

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
    print("\nEntraînement terminé.")


if __name__ == "__main__":
    main()