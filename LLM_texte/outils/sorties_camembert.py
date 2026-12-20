"""Remplit data/cas_test.jsonl avec les VRAIES sorties du CamemBERT de l'équipe.

Pour chaque cas, la phrase est passée à predict_urgency (predict_text.py), et le résultat est écrit
dans le champ "camembert" du cas. Le reste du cas (phrase, niveau attendu) n'est pas modifié.
À relancer chaque fois que CamemBERT est réentraîné.

Depuis le dossier LLM_texte, avec le Python de l'environnement CamemBERT :
  python outils\\sorties_camembert.py
  python outils\\sorties_camembert.py --cas data\\cas_camarade_test.jsonl --sans-controle

--sans-controle : pour les phrases de test et de validation de la camarade. Elles sont dans son CSV,
mais train.py les met de côté : CamemBERT ne s'entraîne jamais dessus.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from pont_camembert import DOSSIER_CAMEMBERT, CamemBERT  # noqa: E402


def phrases_entrainement(dossier):
    """Phrases vues par CamemBERT pendant son entraînement : elles ne doivent pas servir de cas de test."""
    vues = set()
    for nom in ("dataset_urgence_etendu.csv", "dataset_complement.csv"):
        chemin = Path(dossier) / nom
        if chemin.is_file():
            with open(chemin, encoding="utf-8-sig") as f:
                vues |= {ligne["texte"].strip().lower() for ligne in csv.DictReader(f)}
    return vues


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cas", default=str(RACINE / "data" / "cas_test.jsonl"))
    p.add_argument("--dossier-camembert", help="dossier qui contient predict_text.py")
    p.add_argument("--sans-controle", action="store_true",
                   help="ne pas signaler les phrases présentes dans les CSV (phrases mises de côté par train.py)")
    a = p.parse_args()

    dossier = Path(a.dossier_camembert or DOSSIER_CAMEMBERT)
    camembert = CamemBERT(dossier)
    vues = phrases_entrainement(dossier)

    with open(a.cas, encoding="utf-8") as f:
        cas = [json.loads(ligne) for ligne in f if ligne.strip()]

    for c in cas:
        phrase = c["entree"]["transcription"]
        if not a.sans_controle and phrase.strip().lower() in vues:
            print(f"Attention : la phrase du cas {c['id']} fait partie des données d'entraînement de CamemBERT.")
        r = camembert.analyser(phrase)
        c["entree"]["camembert"] = {"urgency_level": r["urgency_level"], "score": round(float(r["score"]), 4),
                                    "method": r["method"], "critical_phrase": r["critical_phrase"]}
        if "probabilities" in r:
            c["entree"]["camembert"]["probabilities"] = r["probabilities"]

    with open(a.cas, "w", encoding="utf-8") as f:
        for c in cas:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    repartition = collections.Counter(c["entree"]["camembert"]["urgency_level"] for c in cas)
    regles = sum(c["entree"]["camembert"]["method"] != "CamemBERT" for c in cas)
    print(f"{len(cas)} cas mis à jour dans {a.cas}.")
    print(f"Niveaux donnés par CamemBERT : {dict(sorted(repartition.items()))} ; {regles} imposés par la règle des mots d'alerte.")


if __name__ == "__main__":
    main()
