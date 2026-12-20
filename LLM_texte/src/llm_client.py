"""Dialogue avec Ollama, le serveur qui fait tourner le LLM sur l'ordinateur (bibliothèque standard seulement)."""
import json
import urllib.error
import urllib.request

from src import config

# Pas de proxy pour parler au serveur local
_OUVREUR = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ErreurLLM(Exception):
    pass


def interroger_ollama(messages, modele, url, delai):
    corps = {"model": modele, "messages": messages, "stream": False, "format": "json",
             "options": {"temperature": 0, "num_ctx": config.CONTEXTE_MAX}}
    requete = urllib.request.Request(url.rstrip("/") + "/api/chat",
                                     data=json.dumps(corps).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with _OUVREUR.open(requete, timeout=delai) as reponse:
            contenu = json.loads(reponse.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise ErreurLLM(f"Ollama a refusé la requête ({e.code}) : {detail}. "
                        f"Le modèle « {modele} » est-il installé (ollama pull {modele}) ?")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ErreurLLM(f"Ollama injoignable ou trop lent ({e}). Est-il lancé ?")
    try:
        return contenu["message"]["content"]
    except (KeyError, TypeError):
        raise ErreurLLM("Réponse d'Ollama inattendue.")


def ollama_disponible(url) -> bool:
    try:
        with _OUVREUR.open(url.rstrip("/") + "/api/tags", timeout=2):
            return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False
