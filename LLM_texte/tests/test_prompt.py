"""Prompt envoyé au LLM : contenu, et séparation entre exemples et données d'évaluation."""
import json
from pathlib import Path

from src.arbitre import Arbitre
from src.prompt import EXEMPLES, EXEMPLES_DEPARTAGE
from tests.aides import CAS_CHIEN, PAS_DE_DANGER, espion

DOSSIER_DATA = Path(__file__).resolve().parent.parent / "data"


def test_prompt_contient_la_phrase_et_l_historique_mais_pas_le_niveau():
    vus = {}
    Arbitre(client=espion(PAS_DE_DANGER, vus)).arbitrer({**CAS_CHIEN, "historique": ["On parlait de nos animaux"]})
    dernier = vus["messages"][-1]["content"]
    assert "Mon chien s'appelle Danger" in dernier and "On parlait de nos animaux" in dernier
    # Le vérificateur ne voit pas le niveau de CamemBERT : il ne peut pas être influencé par lui
    assert "CamemBERT" not in dernier and "4/5" not in dernier and "61 %" not in dernier


def test_exemples_du_prompt_absents_des_donnees_d_evaluation():
    phrases = set()
    for chemin in DOSSIER_DATA.glob("cas_*.jsonl"):
        with open(chemin, encoding="utf-8") as f:
            phrases |= {json.loads(ligne)["entree"]["transcription"] for ligne in f if ligne.strip()}
    assert phrases
    for message in EXEMPLES + EXEMPLES_DEPARTAGE:
        if message["role"] == "user":
            assert not any(f"« {p} »" in message["content"] for p in phrases), message["content"]
