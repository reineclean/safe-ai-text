"""
SAFE-AI — Classification du niveau d'urgence à partir d'un texte.

Entrée : une chaîne de caractères (texte déjà transcrit ou saisi).
Sortie : un dictionnaire avec le niveau d'urgence (1 à 5), la méthode, le score,
         l'expression critique éventuelle et l'avis du modèle sur chacun des 5 niveaux.

Prérequis : avoir exécuté train.py, qui crée le dossier modele_sauvegarde/.

Utilisation :
    python predict_text.py "Au secours, il y a quelqu'un qui force la porte !"
    python predict_text.py                      # mode interactif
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

# Même expression, sens banal : la règle ne se déclenche pas, et c'est CamemBERT qui décide.
# Les motifs s'appliquent au texte normalisé (minuscules, sans accents,
# apostrophes et traits d'union remplacés par des espaces).
PHRASE_EXCEPTIONS = {
    # « Au feu ! » oui ; « tourne au feu rouge », « cuit au feu de bois », « au feu d'artifice » non
    "au feu": r"(?!\s+(rouge|vert|orange|tricolore|clignotant|suivant|de bois|de camp|de cheminee"
              r"|d artifice|de signalisation|de circulation)\b)",
    # « À l'aide ! » oui ; « à l'aide d'un tournevis », « à l'aide du logiciel » non
    "a l aide": r"(?!\s+(d|de|du|des)\b)",
    # « Laissez-moi ! », « laissez-moi partir », « laissez-moi tranquille » oui ;
    # « laissez-moi finir ma phrase », « laissez-moi réfléchir » non
    "laissez moi": r"(?=\s*$|\s+(partir|sortir|tranquille|en paix)\b)",
}

# « Venez à l'aide de ma mère ! » reste un appel au secours, malgré le « de ».
HELP_REQUEST_FOR_SOMEONE = re.compile(r"\b(venez|viens|venir|allez|courez|accourez)\s+a l aide\b")


def normalize_text(text: str) -> str:
    """Normalise le texte pour faciliter la détection des expressions critiques."""
    text = text.lower().strip()
    # Apostrophes typographiques (’) fréquentes dans les transcriptions : sinon « à l’aide » n'est pas reconnu.
    text = re.sub(r"[’‘ʼ`´]", "'", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    # Apostrophes et traits d'union deviennent des espaces : « sauvez moi » = « sauvez-moi ».
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _build_pattern(phrase: str) -> re.Pattern:
    expression = normalize_text(phrase)
    # \b : mot entier (sinon « au feu » se déclencherait dans « au feuilleton »).
    return re.compile(r"\b" + re.escape(expression) + r"\b" + PHRASE_EXCEPTIONS.get(expression, ""))


CRITICAL_PATTERNS = [(phrase, _build_pattern(phrase)) for phrase in CRITICAL_PHRASES]


def detect_critical_phrase(text: str):
    """Retourne l'expression critique détectée, ou None si aucune n'est trouvée."""
    normalized = normalize_text(text)
    for phrase, pattern in CRITICAL_PATTERNS:
        if pattern.search(normalized):
            return phrase
    if HELP_REQUEST_FOR_SOMEONE.search(normalized):
        return "a l'aide"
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
    # Avis du modèle sur chaque niveau (indice 0 = niveau 1), donné même quand la règle décide :
    # le LLM vérificateur s'en sert pour départager deux niveaux voisins.
    all_probabilities = [round(float(p), 4) for p in probabilities.tolist()]

    result = {
        "text": cleaned_text,
        "urgency_level": predicted_index + 1,  # indices 0..4 -> niveaux 1..5
        "score": float(probabilities[predicted_index].item()),
        "method": "CamemBERT",
        "critical_phrase": None,
        "probabilities": all_probabilities,
    }

    critical_phrase = detect_critical_phrase(cleaned_text)
    if critical_phrase:
        result.update({
            "urgency_level": 5,
            "score": 1.0,
            "method": "Règle prioritaire",
            "critical_phrase": critical_phrase,
        })
    return result


def _print_result(result: dict) -> None:
    print("\n" + "-" * 52)
    print(f"Texte analysé           : {result['text']}")
    print(f"Niveau d'urgence estimé : {result['urgency_level']}/5")
    print(f"Méthode utilisée        : {result['method']}")
    if result["critical_phrase"]:
        print(f"Expression déclencheuse : {result['critical_phrase']}")
        print("Priorité                : alerte déclenchée par une règle explicite.")
    else:
        print(f"Score du modèle         : {result['score']:.2%}")
    avis = "  ".join(f"{niveau}: {p:.0%}" for niveau, p in enumerate(result["probabilities"], start=1))
    print(f"Avis du modèle          : {avis}")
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
        _print_result(predict_urgency(args.texte, tokenizer, model, device))
        return

    print("\nMode interactif (tapez 'exit' ou 'quit' pour arrêter).")
    while True:
        user_text = input("\nTexte à analyser > ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break
        if not user_text:
            print("Veuillez saisir un texte non vide.")
            continue
        _print_result(predict_urgency(user_text, tokenizer, model, device))


if __name__ == "__main__":
    main()
