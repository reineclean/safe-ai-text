"""SAFE-AI — Détection du niveau d'urgence à partir de la voix.

Le programme enregistre 5 secondes, transcrit l'audio avec Whisper,
puis estime le niveau d'urgence avec des règles prioritaires et CamemBERT.

Prérequis : avoir exécuté train.py et généré le dossier modele_sauvegarde/.
"""

import re
import unicodedata

import numpy as np
import sounddevice as sd
import torch
import whisper
from scipy.io.wavfile import write
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# -------------------------
# Configuration
# -------------------------
SAMPLE_RATE = 16_000
DURATION_SECONDS = 5
AUDIO_PATH = "enregistrement.wav"
MODEL_DIR = "./modele_sauvegarde"
WHISPER_MODEL = "small"  # Remplacer par "base" pour une exécution plus légère.

# Expressions explicites qui déclenchent une alerte prioritaire.
CRITICAL_PHRASES = [
    "au secours",
    "à l'aide",
    "a l'aide",
    "au feu",
    "au meurtre",
    "sauvez moi",
    "sauvez-moi",
    "laissez moi",
    "laissez-moi",
]


def normalize_text(text: str) -> str:
    """Normalise le texte pour faciliter la détection des expressions."""
    text = text.lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[^a-z0-9\s'-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def record_audio() -> np.ndarray:
    """Enregistre un extrait audio depuis le microphone."""
    print(f"\nEnregistrement pendant {DURATION_SECONDS} secondes...")
    audio = sd.rec(
        int(DURATION_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    audio = np.squeeze(audio)
    write(AUDIO_PATH, SAMPLE_RATE, audio)
    print(f"Enregistrement sauvegardé temporairement : {AUDIO_PATH}")
    return audio


def transcribe_audio(audio_path: str, whisper_model) -> str:
    """Transcrit un fichier audio en français avec Whisper."""
    result = whisper_model.transcribe(audio_path, language="fr")
    return result.get("text", "").strip()


def detect_critical_phrase(text: str):
    """Retourne l'expression détectée, ou None si aucune n'est trouvée."""
    normalized = normalize_text(text)
    for phrase in CRITICAL_PHRASES:
        if normalize_text(phrase) in normalized:
            return phrase
    return None


def classify_text(text: str, tokenizer, model, device: torch.device):
    """Classe un texte de 1 à 5 et retourne le niveau et le score associé."""
    if not text.strip():
        raise ValueError("Aucun texte n'a été transcrit.")

    critical_phrase = detect_critical_phrase(text)
    if critical_phrase:
        # Le score est une priorité de la règle, pas une probabilité statistique.
        return 5, 1.0, "Règle prioritaire", critical_phrase

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    predicted_index = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[predicted_index].item())
    urgency_level = predicted_index + 1  # Le modèle utilise les indices 0 à 4.
    return urgency_level, confidence, "CamemBERT", None


def main():
    print("=" * 52)
    print("       SAFE-AI — Détection d'urgence vocale")
    print("=" * 52)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Périphérique de calcul : {device}")

    print("\nChargement de Whisper...")
    whisper_model = whisper.load_model(WHISPER_MODEL)

    print("Chargement du modèle CamemBERT entraîné...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    except OSError as error:
        raise SystemExit(
            "Modèle SAFE-AI introuvable. Exécutez d'abord : python train.py\n"
            f"Détail : {error}"
        ) from error

    model.to(device)
    model.eval()

    record_audio()
    print("\nTranscription de l'audio...")
    transcription = transcribe_audio(AUDIO_PATH, whisper_model)
    print(f"Transcription : {transcription or '[aucune parole détectée]'}")

    if not transcription:
        print("Impossible d'estimer l'urgence : aucune parole détectée.")
        return

    level, score, method, phrase = classify_text(
        transcription, tokenizer, model, device
    )

    print("\n" + "-" * 52)
    print(f"Niveau d'urgence estimé : {level}/5")
    print(f"Méthode utilisée : {method}")
    if phrase:
        print(f"Expression déclencheuse : {phrase}")
        print("Priorité : alerte déclenchée par une règle explicite.")
    else:
        print(f"Score du modèle : {score:.2%}")
    print("-" * 52)
    print("Attention : SAFE-AI est un prototype académique, pas un service")
    print("de secours. Une estimation automatique peut être erronée.")


if __name__ == "__main__":
    main()
