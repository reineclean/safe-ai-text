"""Lecture du résultat de CamemBERT et contrôle de la réponse du LLM.

L'arbitre reçoit la phrase transcrite et le dictionnaire renvoyé par predict_urgency()
(module texte de l'équipe, predict_text.py) :
  {"text": "...", "urgency_level": 1..5, "score": 0..1,
   "method": "CamemBERT" ou "Règle prioritaire", "critical_phrase": "au secours" ou None,
   "probabilities": [5 nombres]}   (probabilities : ajouté le 19/12/2026, facultatif)

Deux façons de l'envoyer :
  {"transcription": "...", "historique": [...], "camembert": <sortie de predict_urgency>}
  ou directement la sortie de predict_urgency (la phrase est alors prise dans "text").
"""
import json
import re
import unicodedata
from dataclasses import dataclass, field

from src.config import NIVEAUX


def _sans_accents(texte):
    texte = unicodedata.normalize("NFD", str(texte))
    return "".join(c for c in texte if unicodedata.category(c) != "Mn").lower().strip()


def _lettres(texte):
    return re.sub(r"[^a-z]", "", _sans_accents(texte))


_NIVEAUX_PAR_LIBELLE = {_lettres(libelle): n for n, libelle in NIVEAUX.items()}


def lire_niveau(valeur):
    """4, 4.0, "4", "4/5", "niveau 4", "urgence_4", "Élevé", "faible_a_modere" -> entier 1..5, sinon None."""
    if isinstance(valeur, bool) or valeur is None:
        return None
    if isinstance(valeur, (int, float)):
        return int(valeur) if valeur == int(valeur) and 1 <= valeur <= 5 else None
    texte = _sans_accents(valeur)
    chiffre = re.search(r"(?<!\d)[1-5](?!\d)", texte)
    if chiffre:
        return int(chiffre.group(0))
    return _NIVEAUX_PAR_LIBELLE.get(_lettres(texte))


def _lire_score(valeur):
    """0.61, "61 %", 61 -> 0.61 ; None si absent ou illisible."""
    if valeur is None or isinstance(valeur, bool):
        return None
    try:
        if isinstance(valeur, str):
            valeur = valeur.replace("%", "").replace(",", ".").strip()
        score = float(valeur)
    except (TypeError, ValueError):
        return None
    if score > 1:
        score /= 100
    return min(max(score, 0.0), 1.0)


@dataclass
class Entree:
    transcription: str
    niveau_camembert: int
    score_camembert: float | None = None
    methode: str = "CamemBERT"
    expression_critique: str | None = None
    historique: list = field(default_factory=list)
    probabilites: list | None = None  # avis de CamemBERT sur les niveaux 1 à 5, s'il est fourni

    def regle_prioritaire(self) -> bool:
        """Vrai si CamemBERT n'a pas réfléchi : une expression d'alerte a imposé le niveau 5."""
        return _sans_accents(self.methode).startswith("regle")


def normaliser_entree(donnees: dict) -> Entree:
    if not isinstance(donnees, dict):
        raise ValueError("L'entrée doit être un dictionnaire (objet JSON).")

    bloc = None
    for cle in ("camembert", "resultat_camembert", "texte_camembert"):
        if isinstance(donnees.get(cle), dict):
            bloc = donnees[cle]
            break
    if bloc is None and ("urgency_level" in donnees or "niveau_urgence" in donnees):
        bloc = donnees  # la sortie de predict_urgency a été envoyée telle quelle
    if bloc is None:
        raise ValueError("Il manque le résultat de CamemBERT : clé « camembert » contenant "
                         "la sortie de predict_urgency (urgency_level, score, method).")

    niveau = None
    for cle in ("urgency_level", "niveau_urgence", "niveau", "level"):
        if cle in bloc:
            niveau = lire_niveau(bloc[cle])
            break
    if niveau is None:
        raise ValueError("Niveau de CamemBERT illisible : il faut un entier de 1 à 5 (clé « urgency_level »).")

    score = None
    for cle in ("score", "confiance", "confidence"):
        if cle in bloc:
            score = _lire_score(bloc[cle])
            break

    transcription = (donnees.get("transcription") or donnees.get("texte")
                     or bloc.get("text") or donnees.get("text") or "")
    transcription = str(transcription).strip()
    if not transcription:
        raise ValueError("La transcription est vide : le LLM a besoin de la phrase pour comprendre le contexte.")

    probabilites = bloc.get("probabilities") or bloc.get("probabilites")
    try:
        probabilites = [float(p) for p in probabilites]
        if len(probabilites) != 5:
            probabilites = None
    except (TypeError, ValueError):
        probabilites = None

    historique = donnees.get("historique") or []
    if isinstance(historique, str):
        historique = [historique]

    return Entree(
        transcription=transcription,
        niveau_camembert=niveau,
        score_camembert=score,
        methode=str(bloc.get("method") or bloc.get("methode") or "CamemBERT"),
        expression_critique=bloc.get("critical_phrase") or bloc.get("expression_critique") or None,
        historique=[str(h) for h in historique if str(h).strip()],
        probabilites=probabilites,
    )


# ---------- Réponse du LLM ----------

def extraire_json(texte: str):
    """Le LLM peut entourer son JSON de texte : on récupère le premier objet {...}."""
    try:
        return json.loads(texte)
    except (json.JSONDecodeError, TypeError):
        pass
    trouve = re.search(r"\{.*\}", texte or "", re.DOTALL)
    if trouve:
        try:
            return json.loads(trouve.group(0))
        except json.JSONDecodeError:
            return None
    return None


_VRAI = {"true", "oui", "yes", "vrai", "1"}
_FAUX = {"false", "non", "no", "faux", "0"}


def lire_oui_non(valeur):
    """True / False, « oui » / « non », 1 / 0 -> booléen ; None si illisible."""
    if isinstance(valeur, bool):
        return valeur
    if isinstance(valeur, (int, float)) and valeur in (0, 1):
        return bool(valeur)
    texte = _sans_accents(valeur) if isinstance(valeur, str) else ""
    if texte in _VRAI:
        return True
    if texte in _FAUX:
        return False
    return None


def valider_reponse(obj):
    """Renvoie {"vrai_danger": bool, "raison": str}, ou None si le LLM a répondu de travers."""
    if not isinstance(obj, dict):
        return None
    vrai_danger = lire_oui_non(obj.get("vrai_danger"))
    if vrai_danger is None:
        return None
    return {"vrai_danger": vrai_danger, "raison": str(obj.get("raison", "")).strip()}


def valider_choix(obj, niveaux):
    """Réponse au départage ({"niveau": 3}) -> le niveau choisi s'il fait partie des deux proposés, sinon None."""
    if not isinstance(obj, dict):
        return None
    niveau = lire_niveau(obj.get("niveau"))
    return niveau if niveau in niveaux else None
