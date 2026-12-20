"""Données et faux LLM partagés par les tests : aucun vrai LLM ni CamemBERT n'est appelé."""
import json

# Sortie de predict_urgency telle que la renvoie le module texte de l'équipe
SORTIE_CHIEN = {"text": "Mon chien s'appelle Danger", "urgency_level": 4, "score": 0.61,
                "method": "CamemBERT", "critical_phrase": None}
CAS_CHIEN = {"transcription": "Mon chien s'appelle Danger", "camembert": SORTIE_CHIEN}

PAS_DE_DANGER = {"vrai_danger": False, "raison": "Danger est le nom du chien."}
DANGER = {"vrai_danger": True, "raison": "Menace réelle."}


def faux_llm(reponse):
    """Faux LLM qui renvoie toujours la même réponse (texte brut ou objet JSON)."""
    return lambda messages: reponse if isinstance(reponse, str) else json.dumps(reponse)


def espion(reponse, vus):
    """Faux LLM qui garde les messages reçus dans vus["messages"]."""
    def client(messages):
        vus["messages"] = messages
        return json.dumps(reponse)
    return client


def llm_double(verification, choix, vus=None):
    """Faux LLM : répond à la vérification, puis au départage (reconnu à « Niveaux possibles »)."""
    def client(messages):
        departage = "Niveaux possibles" in messages[-1]["content"]
        if vus is not None:
            vus.append("departage" if departage else "verification")
        return json.dumps({"niveau": choix} if departage else verification)
    return client


def cas_hesitant(niveau, probabilites):
    """Cas où CamemBERT donne ses probabilités pour les niveaux 1 à 5."""
    return {"transcription": "J'ai mal au genou depuis hier",
            "camembert": {"urgency_level": niveau, "score": max(probabilites), "method": "CamemBERT",
                          "critical_phrase": None, "probabilities": probabilites}}
