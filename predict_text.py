"""
SAFE-AI — Classification du niveau d'urgence à partir d'un texte.

Entrée : une chaîne de caractères (texte déjà transcrit ou saisi).
Sortie : niveau d'urgence (1 à 5), méthode, score/priorité et expression critique.

Prérequis : avoir exécuté train.py et généré le dossier modele_sauvegarde/.
"""

import argparse
import re
import unicodedata

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "./modele_sauvegarde"
MAX_LENGTH = 128

# Expressions explicites qui déclenchent une alerte prioritaire (niveau 5).
CRITICAL_PHRASES = [
    "au secours",
    "a l'aide",
    "au feu",
    "au meurtre",
    "sauvez-moi",
    "laissez-moi",
]


def normalize_text(text: str) -> str:
    """Normalise le texte pour faciliter la détection des expressions critiques."""
    text = text.lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[^a-z0-9\s'-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def detect_critical_phrase(text: str):
    """Retourne l'expression détectée, ou None si aucune n'est trouvée."""
    normalized = normalize_text(text)
    for phrase in CRITICAL_PHRASES:
        if normalize_text(phrase) in normalized:
            return phrase
    return None


def load_urgency_classifier(model_dir: str = MODEL_DIR):
    """Charge le tokenizer, le modèle CamemBERT entraîné et le device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    except OSError as error:
        raise RuntimeError(
            f"Modèle SAFE-AI introuvable dans '{model_dir}'. "
            "Exécutez d'abord : python train.py"
        ) from error

    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict_urgency(text: str, tokenizer, model, device: torch.device) -> dict:
    """Classe un texte de 1 à 5 et retourne un dictionnaire de résultats."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Le texte d'entrée est vide.")

    cleaned_text = text.strip()
    critical_phrase = detect_critical_phrase(cleaned_text)
    if critical_phrase:
        return {
            "text": cleaned_text,
            "urgency_level": 5,
            "score": 1.0,
            "method": "Règle prioritaire",
            "critical_phrase": critical_phrase,
        }

    inputs = tokenizer(
        cleaned_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    predicted_index = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[predicted_index].item())
    urgency_level = predicted_index + 1  # Indices 0..4 -> niveaux 1..5

    return {
        "text": cleaned_text,
        "urgency_level": urgency_level,
        "score": confidence,
        "method": "CamemBERT",
        "critical_phrase": None,
    }


def _print_result(result: dict) -> None:
    print("\n" + "-" * 52)
    print(f"Texte analysé          : {result['text']}")
    print(f"Niveau d'urgence estimé : {result['urgency_level']}/5")
    print(f"Méthode utilisée       : {result['method']}")
    if result["critical_phrase"]:
        print(f"Expression déclencheuse: {result['critical_phrase']}")
        print("Priorité               : alerte déclenchée par une règle explicite.")
    else:
        print(f"Score du modèle        : {result['score']:.2%}")
    print("-" * 52)


def main():
    parser = argparse.ArgumentParser(
        description="SAFE-AI — Estimation du niveau d'urgence (1 à 5) à partir d'un texte."
    )
    parser.add_argument(
        "texte",
        nargs="?",
        help="Texte à analyser (si omis, lance une saisie interactive).",
    )
    parser.add_argument(
        "--model-dir",
        default=MODEL_DIR,
        help="Chemin vers le dossier du modèle entraîné.",
    )
    args = parser.parse_args()

    print("=" * 52)
    print("       SAFE-AI — Détection d'urgence textuelle")
    print("=" * 52)

    tokenizer, model, device = load_urgency_classifier(args.model_dir)
    print(f"Périphérique de calcul : {device}")

    if args.texte:
        result = predict_urgency(args.texte, tokenizer, model, device)
        _print_result(result)
        return

    print("\nMode interactif (tapez 'exit' ou 'quit' pour arrêter).")
    while True:
        user_text = input("\nTexte à analyser > ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break
        if not user_text:
            print("Veuillez saisir un texte non vide.")
            continue
        try:
            result = predict_urgency(user_text, tokenizer, model, device)
            _print_result(result)
        except ValueError as err:
            print(f"Erreur : {err}")


if __name__ == "__main__":
    main()