"""Pont vers le module texte de l'équipe (predict_text.py : règle des mots d'alerte + CamemBERT).

Le vérificateur (src/arbitre.py et ses modules) n'utilise que la bibliothèque standard. Ce fichier, lui, a besoin de torch et transformers :
lancez-le avec le Python de l'environnement CamemBERT (voir README).

Le module texte est cherché, dans l'ordre :
  1. dans le dossier donné par la variable d'environnement SAFEAI_CAMEMBERT_DIR ;
  2. dans le dossier camembert_ameliore/ voisin (organisation du dépôt GitHub) ;
  3. dans le dossier téléchargé à côté de Projet_SAFE_AI (organisation de l'ordinateur du projet).
Si le modèle est ailleurs que dans son sous-dossier modele_sauvegarde : variable SAFEAI_CAMEMBERT_MODELE.
"""
import os
import sys
from pathlib import Path

LLM_TEXTE = Path(__file__).resolve().parent.parent  # dossier LLM_texte
_CANDIDATS = [
    LLM_TEXTE.parent / "camembert_ameliore",
    LLM_TEXTE.parent.parent / "safe-ai-text-feature-safe-ai-improvements" / "safe-ai-text-feature-safe-ai-improvements",
]
DOSSIER_CAMEMBERT = Path(os.environ.get("SAFEAI_CAMEMBERT_DIR") or next(
    (d for d in _CANDIDATS if (d / "predict_text.py").is_file()), _CANDIDATS[0]))


class CamemBERT:
    """camembert = CamemBERT() ; camembert.analyser("phrase") -> sortie de predict_urgency."""

    def __init__(self, dossier=None, dossier_modele=None):
        dossier = Path(dossier or DOSSIER_CAMEMBERT)
        if not (dossier / "predict_text.py").is_file():
            raise RuntimeError(f"predict_text.py introuvable dans « {dossier} ». "
                               "Indiquez le dossier du module texte avec la variable SAFEAI_CAMEMBERT_DIR.")
        modele = Path(dossier_modele or os.environ.get("SAFEAI_CAMEMBERT_MODELE") or dossier / "modele_sauvegarde")
        if str(dossier) not in sys.path:
            sys.path.insert(0, str(dossier))
        import predict_text
        self._predict_text = predict_text
        self.tokenizer, self.model, self.device = predict_text.load_urgency_classifier(str(modele))

    def analyser(self, texte: str) -> dict:
        return self._predict_text.predict_urgency(texte, self.tokenizer, self.model, self.device)
