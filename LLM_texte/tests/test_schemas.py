"""Lecture de l'entrée (sortie de predict_urgency) et de la réponse du LLM."""
import pytest

from src.schemas import normaliser_entree, valider_reponse
from tests.aides import SORTIE_CHIEN, cas_hesitant


def test_sortie_de_predict_urgency_acceptee_telle_quelle():
    e = normaliser_entree(SORTIE_CHIEN)
    assert e.transcription == "Mon chien s'appelle Danger"
    assert e.niveau_camembert == 4 and e.score_camembert == pytest.approx(0.61)
    assert not e.regle_prioritaire()


def test_nouvelle_sortie_avec_probabilites_acceptee():
    sortie = {**SORTIE_CHIEN, "probabilities": [0.1, 0.1, 0.1, 0.6, 0.1]}
    assert normaliser_entree(sortie).niveau_camembert == 4


def test_formats_tolerants():
    e = normaliser_entree({"transcription": "x", "historique": "avant",
                           "camembert": {"urgency_level": "4/5", "score": "61 %"}})
    assert e.niveau_camembert == 4 and e.score_camembert == pytest.approx(0.61) and e.historique == ["avant"]
    assert normaliser_entree({"texte": "x", "camembert": {"niveau": "Élevé"}}).niveau_camembert == 4
    regle = normaliser_entree({"transcription": "Au secours", "camembert": {
        "urgency_level": 5, "score": 1.0, "method": "Règle prioritaire", "critical_phrase": "au secours"}})
    assert regle.regle_prioritaire() and regle.expression_critique == "au secours"


@pytest.mark.parametrize("donnees", [
    {"transcription": "x"},                                         # pas de CamemBERT
    {"transcription": "x", "camembert": {"urgency_level": 7}},     # niveau hors échelle
    {"transcription": "x", "camembert": {"score_danger": 0.8}},    # ancien format (score seul)
    {"transcription": "  ", "camembert": {"urgency_level": 2}},    # phrase vide
])
def test_entrees_invalides_refusees(donnees):
    with pytest.raises(ValueError):
        normaliser_entree(donnees)


def test_probabilites_illisibles_ignorees():
    assert normaliser_entree(cas_hesitant(3, [0.5, 0.5])).probabilites is None
    assert normaliser_entree(cas_hesitant(3, "beaucoup")).probabilites is None


def test_reponse_oui_non_tolerante():
    assert valider_reponse({"vrai_danger": "non", "raison": "film"}) == {"vrai_danger": False, "raison": "film"}
    assert valider_reponse({"vrai_danger": 1}) == {"vrai_danger": True, "raison": ""}


@pytest.mark.parametrize("obj", [None, "texte", {"raison": "x"}, {"vrai_danger": "peut-être"}])
def test_reponse_incomplete_refusee(obj):
    assert valider_reponse(obj) is None
