"""Compare CamemBERT seul et CamemBERT + vérificateur LLM sur data/cas_test.jsonl (ou --cas).

Les cas doivent d'abord contenir les vraies sorties de CamemBERT (python -m src.sorties_camembert).

Depuis le dossier LLM_texte :
  python -m src.evaluer              # avec le LLM (Ollama doit tourner)
  python -m src.evaluer --detail     # affiche chaque cas et la justification du LLM
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from src import config
from src.arbitre import Arbitre
from src.llm_client import ollama_disponible

DOSSIER = Path(__file__).resolve().parent.parent  # dossier LLM_texte


def charger_cas(chemin):
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def mesurer(predictions, cas):
    n = len(cas)
    attendus = [c["attendu"]["niveau"] for c in cas]
    seuil = config.NIVEAU_DANGER
    exact = sum(p == a for p, a in zip(predictions, attendus))
    # « à un niveau près » : la frontière entre deux niveaux voisins est souvent discutable
    proche = sum(abs(p - a) <= 1 for p, a in zip(predictions, attendus))
    bon_danger = sum((p >= seuil) == (a >= seuil) for p, a in zip(predictions, attendus))
    fausses = sum(p >= seuil > a for p, a in zip(predictions, attendus))
    manques = sum(a >= seuil > p for p, a in zip(predictions, attendus))
    ecart = sum(abs(p - a) for p, a in zip(predictions, attendus)) / n
    return {"niveau_exact": f"{exact}/{n}", "a_un_niveau_pres": f"{proche}/{n}",
            "danger_correct": f"{bon_danger}/{n}", "fausses_alertes": fausses,
            "dangers_manques": manques, "ecart_moyen": round(ecart, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cas", default=str(DOSSIER / "data" / "cas_test.jsonl"))
    p.add_argument("--modele")
    p.add_argument("--detail", action="store_true")
    a = p.parse_args()

    cas = charger_cas(a.cas)
    sans_camembert = [c["id"] for c in cas if "camembert" not in c["entree"]]
    if sans_camembert:
        sys.exit(f"Les cas {sans_camembert} n'ont pas de résultat CamemBERT. Lancez d'abord, avec le Python "
                 "de l'environnement CamemBERT : python -m src.sorties_camembert")

    resultats = {"CamemBERT seul": [c["entree"]["camembert"]["urgency_level"] for c in cas]}
    decisions_llm = None
    if ollama_disponible(config.OLLAMA_URL):
        arbitre = Arbitre(modele=a.modele)
        decisions_llm = []
        for c in cas:
            print(f"  cas {c['id']}/{len(cas)}…", end="\r")
            decisions_llm.append(arbitre.arbitrer(c["entree"]))
        resultats[f"+ vérificateur ({arbitre.modele})"] = [d["niveau"] for d in decisions_llm]
    else:
        print(f"Ollama ne répond pas sur {config.OLLAMA_URL} : seule la ligne CamemBERT est calculée.\n")

    print(f"{'Méthode':30} {'Niveau exact':>13} {'±1 niveau':>10} {'Danger OK':>10} "
          f"{'Fausses alertes':>16} {'Dangers manqués':>16} {'Écart moyen':>12}")
    bilan = {}
    for nom, preds in resultats.items():
        m = mesurer(preds, cas)
        bilan[nom] = m
        print(f"{nom:30} {m['niveau_exact']:>13} {m['a_un_niveau_pres']:>10} {m['danger_correct']:>10} "
              f"{m['fausses_alertes']:>16} {m['dangers_manques']:>16} {m['ecart_moyen']:>12}")

    if decisions_llm:
        attendus = [c["attendu"]["niveau"] for c in cas]
        cam = resultats["CamemBERT seul"]
        modifies = [i for i, d in enumerate(decisions_llm) if d["niveau"] != cam[i]]
        mieux = sum(abs(decisions_llm[i]["niveau"] - attendus[i]) < abs(cam[i] - attendus[i]) for i in modifies)
        pire = sum(abs(decisions_llm[i]["niveau"] - attendus[i]) > abs(cam[i] - attendus[i]) for i in modifies)
        echecs = sum(d["source"].startswith("camembert") for d in decisions_llm)
        duree = sum(d["duree_s"] for d in decisions_llm) / len(decisions_llm)
        confirmes = sum(d["verdict"] == "confirmé" for d in decisions_llm)
        print(f"\nLe vérificateur a confirmé CamemBERT dans {confirmes} cas sur {len(cas)} "
              f"et modifié son niveau dans {len(modifies)} cas : "
              f"{mieux} plus proches de l'attendu, {pire} plus loin, {len(modifies) - mieux - pire} à égale distance.")
        departages = [d["departage"] for d in decisions_llm if d.get("departage")]
        if departages:
            print(f"Départages entre deux niveaux voisins : {len(departages)} questions, "
                  f"dont {sum(dp['choix'] is not None for dp in departages)} réponses valides.")
        print(f"Temps moyen par phrase : {duree:.1f} s.")
        if echecs:
            print(f"Attention : le LLM a échoué sur {echecs} cas (niveau de CamemBERT conservé).")

    if a.detail:
        print()
        for i, c in enumerate(cas):
            ligne = " | ".join(f"{nom.split(' (')[0]} : {preds[i]}" for nom, preds in resultats.items())
            print(f"[{c['id']:>2}] {c['description']} — attendu {c['attendu']['niveau']} — {ligne}")
            if decisions_llm:
                print(f"     {decisions_llm[i]['source']} : {decisions_llm[i]['justification']}")

    sortie = DOSSIER / "results"
    sortie.mkdir(exist_ok=True)
    fichier = sortie / f"evaluation_{datetime.now():%Y%m%d_%H%M}.json"
    with open(fichier, "w", encoding="utf-8") as f:
        json.dump({"bilan": bilan, "predictions": resultats, "decisions_llm": decisions_llm},
                  f, ensure_ascii=False, indent=2)
    print(f"\nRésultats enregistrés dans {fichier}")


if __name__ == "__main__":
    main()
