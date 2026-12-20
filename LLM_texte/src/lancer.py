"""Lancer l'arbitre sur une phrase, depuis le terminal (dossier LLM_texte).

Avec un résultat CamemBERT donné à la main :
  python -m src.lancer --texte "Mon chien s'appelle Danger" --niveau 4 --score 0.62
  python -m src.lancer --texte "Au secours, au feu !" --niveau 5 --methode "Règle prioritaire" --expression "au secours"
  python -m src.lancer --texte "Il est toujours derrière moi" --niveau 2 --historique "Un homme me suit depuis la gare"
  python -m src.lancer --fichier data/exemple_entree.json

Sans --niveau, le vrai CamemBERT est appelé : lancez alors avec le Python de l'environnement CamemBERT.
  python -m src.lancer --texte "Mon chien s'appelle Danger"       (avec le Python de l'environnement CamemBERT)

--sans-llm : garde le niveau de CamemBERT (avec le garde-fou), pour comparer.
"""
import argparse
import json
import sys

from src.arbitre import Arbitre


def main():
    p = argparse.ArgumentParser(description="Arbitre SAFE-AI (texte + CamemBERT)")
    p.add_argument("--fichier", help="fichier JSON d'entrée")
    p.add_argument("--texte", help="phrase transcrite")
    p.add_argument("--niveau", help="niveau donné par CamemBERT (1 à 5) ; sans lui, CamemBERT est lancé")
    p.add_argument("--score", help="confiance de CamemBERT (0-1 ou %%)")
    p.add_argument("--methode", default="CamemBERT", help="« CamemBERT » ou « Règle prioritaire »")
    p.add_argument("--expression", help="expression critique repérée par la règle")
    p.add_argument("--historique", action="append", default=[], help="phrase précédente (option répétable)")
    p.add_argument("--modele", help="modèle Ollama (par défaut : voir src/config.py)")
    p.add_argument("--sans-llm", action="store_true", help="garder le niveau de CamemBERT")
    a = p.parse_args()

    if a.fichier:
        with open(a.fichier, encoding="utf-8") as f:
            donnees = json.load(f)
    elif a.texte is not None:
        if a.niveau is not None:
            camembert = {"urgency_level": a.niveau, "score": a.score, "method": a.methode,
                         "critical_phrase": a.expression}
        else:
            try:
                from src.pont_camembert import CamemBERT
                camembert = CamemBERT().analyser(a.texte)
            except (ImportError, RuntimeError) as e:
                sys.exit(f"CamemBERT indisponible ({e}).\nDonnez --niveau, ou lancez avec le Python "
                         "de l'environnement CamemBERT (voir README).")
            print("CamemBERT :", json.dumps(camembert, ensure_ascii=False))
        donnees = {"transcription": a.texte, "historique": a.historique, "camembert": camembert}
    else:
        p.error("donnez --fichier ou --texte")

    try:
        decision = Arbitre(modele=a.modele, utiliser_llm=not a.sans_llm).arbitrer(donnees)
    except ValueError as e:
        sys.exit(f"Entrée invalide : {e}")
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
