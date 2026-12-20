"""Arbitre complet, avec un faux LLM : vérification, secours, garde-fou et départage."""
import pytest

from src.arbitre import Arbitre
from src.llm_client import ErreurLLM
from tests.aides import CAS_CHIEN, DANGER, PAS_DE_DANGER, SORTIE_CHIEN, cas_hesitant, faux_llm, llm_double


# ---------- Vérification et secours ----------

def test_l_arbitre_leve_l_alerte_du_chien_danger():
    d = Arbitre(client=faux_llm(PAS_DE_DANGER)).arbitrer(CAS_CHIEN)
    assert d["source"] == "llm" and d["verdict"] == "corrigé" and d["niveau"] == 1 and d["libelle"] == "Faible"
    assert d["danger"] is False and d["niveau_camembert"] == 4 and d["correction"] == -3
    assert d["verification"] == PAS_DE_DANGER
    assert "CamemBERT disait 4" in d["justification"] and "nom du chien" in d["justification"]


def test_l_arbitre_confirme_camembert():
    d = Arbitre(client=faux_llm(DANGER)).arbitrer(CAS_CHIEN)
    assert d["verdict"] == "confirmé" and d["niveau"] == 4 and d["correction"] == 0


def test_arbitrer_texte_avec_la_sortie_de_predict_urgency():
    d = Arbitre(client=faux_llm(PAS_DE_DANGER)).arbitrer_texte("Mon chien s'appelle Danger", SORTIE_CHIEN)
    assert d["niveau"] == 1 and d["niveau_camembert"] == 4


def test_json_entoure_de_texte():
    brut = 'Voici : {"vrai_danger": true, "raison": "menace"}'
    d = Arbitre(client=faux_llm(brut)).arbitrer({**CAS_CHIEN, "camembert": {"urgency_level": 1}})
    assert d["niveau"] == 4 and d["danger"] is True and d["verdict"] == "corrigé"


def test_reponse_invalide_garde_camembert():
    d = Arbitre(client=faux_llm("je ne sais pas")).arbitrer(CAS_CHIEN)
    assert d["source"] == "camembert" and d["niveau"] == 4 and d["verdict"] == "non vérifié"
    assert "avertissement" in d


def test_llm_injoignable_garde_camembert():
    def panne(messages):
        raise ErreurLLM("hors ligne")

    d = Arbitre(client=panne).arbitrer(CAS_CHIEN)
    assert d["source"] == "camembert" and d["niveau"] == 4 and d["correction"] == 0


def test_sans_llm_le_client_n_est_pas_appele():
    def interdit(messages):
        raise AssertionError("le LLM ne devait pas être appelé")

    d = Arbitre(client=interdit, utiliser_llm=False).arbitrer(CAS_CHIEN)
    assert d["source"] == "camembert" and d["niveau"] == 4


# ---------- Garde-fou ----------

def test_garde_fou_appel_a_l_aide():
    cas = {"transcription": "Au secours, aidez-moi !",
           "camembert": {"urgency_level": 5, "score": 1.0, "method": "Règle prioritaire"}}
    d = Arbitre(client=faux_llm(PAS_DE_DANGER)).arbitrer(cas)
    assert d["niveau"] == 3 and d["source"] == "llm+garde-fou"


def test_garde_fou_ne_baisse_jamais():
    cas = {"transcription": "Au secours, il ne respire plus", "camembert": {"urgency_level": 5}}
    d = Arbitre(client=faux_llm(DANGER)).arbitrer(cas)
    assert d["niveau"] == 5 and d["source"] == "llm"


# ---------- Départage entre deux niveaux voisins ----------

def test_camembert_hesitant_le_llm_departage():
    vus = []
    d = Arbitre(client=llm_double(PAS_DE_DANGER, 2, vus)).arbitrer(cas_hesitant(3, [0.05, 0.38, 0.45, 0.07, 0.05]))
    assert vus == ["verification", "departage"]
    assert d["niveau"] == 2 and d["verdict"] == "corrigé" and d["departage"] == {"entre": [2, 3], "choix": 2}
    assert "le LLM a choisi 2" in d["justification"]


def test_camembert_sur_de_lui_pas_de_departage():
    vus = []
    d = Arbitre(client=llm_double(PAS_DE_DANGER, 2, vus)).arbitrer(cas_hesitant(3, [0.05, 0.15, 0.70, 0.05, 0.05]))
    assert vus == ["verification"] and d["niveau"] == 3 and d["departage"] is None


@pytest.mark.parametrize("probabilites", [
    [0.05, 0.05, 0.42, 0.40, 0.08],   # 3 et 4 : de part et d'autre du seuil, déjà tranché par le vérificateur
    [0.05, 0.40, 0.08, 0.05, 0.42],   # 5 et 2 : pas voisins
])
def test_pas_de_departage_hors_niveaux_voisins_du_meme_cote(probabilites):
    vus = []
    niveau = max(range(1, 6), key=lambda n: probabilites[n - 1])
    reponse = DANGER if niveau >= 4 else PAS_DE_DANGER
    Arbitre(client=llm_double(reponse, 4, vus)).arbitrer(cas_hesitant(niveau, probabilites))
    assert vus == ["verification"]


def test_alerte_declenchee_pas_de_departage():
    vus = []
    d = Arbitre(client=llm_double(DANGER, 5, vus)).arbitrer(cas_hesitant(2, [0.2, 0.45, 0.05, 0.05, 0.25]))
    assert vus == ["verification"] and d["niveau"] == 4 and d["departage"] is None


def test_alerte_levee_pas_de_departage():
    vus = []
    d = Arbitre(client=llm_double(PAS_DE_DANGER, 3, vus)).arbitrer(cas_hesitant(5, [0.05, 0.05, 0.1, 0.38, 0.42]))
    assert vus == ["verification"] and d["niveau"] == 1


def test_departage_invalide_garde_le_niveau():
    d = Arbitre(client=llm_double(PAS_DE_DANGER, 5)).arbitrer(cas_hesitant(3, [0.05, 0.38, 0.45, 0.07, 0.05]))
    assert d["niveau"] == 3 and d["departage"] == {"entre": [2, 3], "choix": None}


def test_regle_prioritaire_pas_de_departage():
    vus = []
    cas = {"transcription": "Au secours !", "camembert": {"urgency_level": 5, "score": 1.0, "method": "Règle prioritaire",
           "critical_phrase": "au secours", "probabilities": [0.05, 0.05, 0.1, 0.42, 0.38]}}
    d = Arbitre(client=llm_double(DANGER, 4, vus)).arbitrer(cas)
    assert vus == ["verification"] and d["niveau"] == 5
