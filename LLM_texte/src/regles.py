"""Secours sans LLM et garde-fou appliqué à toute décision.

- decision_secours : si le LLM est absent, trop lent ou répond de travers, on garde le niveau de CamemBERT.
- appliquer_garde_fous : un appel à l'aide explicite ne descend jamais sous NIVEAU_PLANCHER_APPEL_AIDE.
  Le garde-fou ne peut que relever un niveau, jamais le baisser.
"""
import re

from src.config import NIVEAU_PLANCHER_APPEL_AIDE

APPEL_AIDE = re.compile(
    r"\bau secours\b"
    # « à l'aide ! » oui ; « à l'aide d'un tournevis », « à l'aide du logiciel » non
    r"|\b[aà] l'aide\b(?!\s*(d'|de\b|du\b|des\b))"
    # « aidez-moi ! » oui ; « aidez-moi à porter ce carton » non
    r"|\b(aidez|aide|sauvez|sauve)[- ]moi\b(?!\s+(un peu\s+)?[aà]\s)"
    r"|\bau meurtre\b"
    # « au feu ! » oui ; « tourne au feu rouge », « feu de camp », « feu d'artifice » non
    r"|\bau feu\b(?!\s+(rouge|vert|orange|tricolore|suivant|de (bois|camp|chemin[ée]e))|\s+d'artifice)"
    r"|\bappel(ez|le) (vite |tout de suite |imm[ée]diatement )?"
    r"(les secours|le samu|le 15|le 17|le 18|le 112|une ambulance|les pompiers|la police)\b"
    # « je meurs de faim », « je vais mourir de rire » ne sont pas des appels à l'aide
    r"|\bje (vais mourir|meurs)\b(?! de (faim|soif|rire|honte|chaud|froid|fatigue|envie|ennui))",
    re.IGNORECASE,
)


def contient_appel_aide(texte: str) -> bool:
    return bool(APPEL_AIDE.search(texte or ""))


def decision_secours(entree) -> dict:
    """Sans LLM : on garde le niveau de CamemBERT."""
    if entree.regle_prioritaire():
        detail = f"règle des mots d'alerte ({entree.expression_critique or 'expression critique'})"
    elif entree.score_camembert is not None:
        detail = f"confiance {entree.score_camembert:.0%}"
    else:
        detail = "confiance inconnue"
    return {
        "niveau": entree.niveau_camembert,
        "justification": f"Sans LLM : niveau de CamemBERT conservé ({detail}).",
    }


def niveau_plancher(entree) -> int:
    """Niveau en dessous duquel on ne descend jamais, quoi que dise le LLM."""
    if contient_appel_aide(entree.transcription):
        return NIVEAU_PLANCHER_APPEL_AIDE
    return 1


def appliquer_garde_fous(sortie: dict, entree) -> dict:
    plancher = niveau_plancher(entree)
    if sortie["niveau"] < plancher:
        sortie = dict(sortie)
        sortie["niveau"] = plancher
        sortie["justification"] += f" [Garde-fou : appel à l'aide explicite, niveau relevé à {plancher}.]"
        sortie["source"] = sortie.get("source", "") + "+garde-fou"
    return sortie
