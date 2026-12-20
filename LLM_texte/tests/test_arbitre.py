"""Tests sans LLM réel ni CamemBERT : un faux LLM simule les réponses. Lancer avec : python -m pytest"""
import json
from pathlib import Path

import pytest

from arbitre import Arbitre, normaliser_entree
from arbitre.regles import contient_appel_aide
from arbitre.schemas import valider_reponse
from arbitre.verification import verifier

# Sortie de predict_urgency telle que la renvoie le module texte de l'équipe
SORTIE_CHIEN = {"text": "Mon chien s'appelle Danger", "urgency_level": 4, "score": 0.61,
                "method": "CamemBERT", "critical_phrase": None}
CAS_CHIEN = {"transcription": "Mon chien s'appelle Danger", "camembert": SORTIE_CHIEN}

PAS_DE_DANGER = {"vrai_danger": False, "raison": "Danger est le nom du chien."}
DANGER = {"vrai_danger": True, "raison": "Menace réelle."}


def faux_llm(reponse):
    return lambda messages: reponse if isinstance(reponse, str) else json.dumps(reponse)


def espion(reponse, vus):
    def client(messages):
        vus["messages"] = messages
        return json.dumps(reponse)
    return client


# ---------- Lecture de l'entrée ----------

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


# ---------- Réponse du LLM ----------

def test_reponse_oui_non_tolerante():
    assert valider_reponse({"vrai_danger": "non", "raison": "film"}) == {"vrai_danger": False, "raison": "film"}
    assert valider_reponse({"vrai_danger": 1}) == {"vrai_danger": True, "raison": ""}


@pytest.mark.parametrize("obj", [None, "texte", {"raison": "x"}, {"vrai_danger": "peut-être"}])
def test_reponse_incomplete_refusee(obj):
    assert valider_reponse(obj) is None


# ---------- Vérification : confirmer ou corriger la décision d'alerte de CamemBERT ----------

@pytest.mark.parametrize("niveau,vrai_danger", [(1, False), (2, False), (3, False), (4, True), (5, True)])
def test_meme_avis_niveau_confirme(niveau, vrai_danger):
    v = verifier(niveau, vrai_danger)
    assert v["verdict"] == "confirmé" and v["niveau"] == niveau


@pytest.mark.parametrize("niveau", [4, 5])
def test_alerte_sans_danger_reel_levee(niveau):
    v = verifier(niveau, False)
    assert v["verdict"] == "corrigé" and v["niveau"] == 1


@pytest.mark.parametrize("niveau", [1, 2, 3])
def test_danger_reel_non_vu_declenche_l_alerte(niveau):
    v = verifier(niveau, True)
    assert v["verdict"] == "corrigé" and v["niveau"] == 4


# ---------- Arbitre complet ----------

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
    from arbitre.llm_client import ErreurLLM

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


@pytest.mark.parametrize("phrase", ["Au secours !", "À l'aide !", "Aidez-moi, vite", "Au feu !",
                                    "Appelez le SAMU", "Appelle les pompiers", "Je vais mourir"])
def test_appels_a_l_aide_reconnus(phrase):
    assert contient_appel_aide(phrase)


@pytest.mark.parametrize("phrase", ["Tourne à gauche au feu rouge", "J'ai réparé l'étagère à l'aide d'un tournevis",
                                    "Je meurs de faim", "Aidez-moi à porter ce carton",
                                    "Laissez-moi finir ma phrase", "On a vu un feu d'artifice"])
def test_expressions_banales_ignorees(phrase):
    assert not contient_appel_aide(phrase)


# ---------- Prompt ----------

def test_prompt_contient_la_phrase_et_l_historique_mais_pas_le_niveau():
    vus = {}
    Arbitre(client=espion(PAS_DE_DANGER, vus)).arbitrer({**CAS_CHIEN, "historique": ["On parlait de nos animaux"]})
    dernier = vus["messages"][-1]["content"]
    assert "Mon chien s'appelle Danger" in dernier and "On parlait de nos animaux" in dernier
    # Le vérificateur ne voit pas le niveau de CamemBERT : il ne peut pas être influencé par lui
    assert "CamemBERT" not in dernier and "4/5" not in dernier and "61 %" not in dernier


def test_exemples_du_prompt_absents_des_donnees_d_evaluation():
    from arbitre.prompt import EXEMPLES, EXEMPLES_DEPARTAGE
    phrases = set()
    for chemin in (Path(__file__).resolve().parent.parent / "data").glob("cas_*.jsonl"):
        with open(chemin, encoding="utf-8") as f:
            phrases |= {json.loads(l)["entree"]["transcription"] for l in f if l.strip()}
    assert phrases
    for message in EXEMPLES + EXEMPLES_DEPARTAGE:
        if message["role"] == "user":
            assert not any(f"« {p} »" in message["content"] for p in phrases), message["content"]


# ---------- Départage entre deux niveaux voisins ----------

def llm_double(verification, choix, vus=None):
    """Faux LLM : répond à la vérification, puis au départage (reconnu à « Niveaux possibles »)."""
    def client(messages):
        departage = "Niveaux possibles" in messages[-1]["content"]
        if vus is not None:
            vus.append("departage" if departage else "verification")
        return json.dumps({"niveau": choix} if departage else verification)
    return client


def cas_hesitant(niveau, probabilites):
    return {"transcription": "J'ai mal au genou depuis hier",
            "camembert": {"urgency_level": niveau, "score": max(probabilites), "method": "CamemBERT",
                          "critical_phrase": None, "probabilities": probabilites}}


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


def test_probabilites_illisibles_ignorees():
    assert normaliser_entree(cas_hesitant(3, [0.5, 0.5])).probabilites is None
    assert normaliser_entree(cas_hesitant(3, "beaucoup")).probabilites is None
