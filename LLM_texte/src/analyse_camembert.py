"""Analyse du module texte de la camarade, SEUL (sans arbitre).

Reproduit exactement le découpage de train.py (seed 42, dédoublonnage, stratification 70/15/15),
puis mesure le modèle sauvegardé sur chaque partie :
  - « modèle brut » = CamemBERT seul, comme dans son evaluation_test.json ;
  - « predict_urgency » = ce qu'elle renvoie vraiment (règle des mots d'alerte + CamemBERT).
Écrit aussi ses phrases de test / validation au format des cas de LLM_texte (pour python -m src.evaluer --cas).

Depuis le dossier LLM_texte, avec le Python de l'environnement CamemBERT :
  python -m src.analyse_camembert <dossier du module texte> <dossier de sortie>
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

DOSSIER = Path(sys.argv[1])
SORTIE = Path(sys.argv[2])
sys.path.insert(0, str(DOSSIER))
import predict_text  # noqa: E402

SEED = 42
df = pd.read_csv(DOSSIER / "dataset_urgence_etendu.csv", encoding="utf-8-sig")
df = df[["texte", "label"]].dropna()
df["texte"] = df["texte"].astype(str).str.strip()
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna()
df = df[df["texte"] != ""]
df["label"] = df["label"].astype(int)
df = df.drop_duplicates(subset=["texte"]).reset_index(drop=True)
df["labels"] = df["label"] - 1
df = df[["texte", "labels"]]
print("Répartition du dataset (niveau: nombre):", dict(sorted(Counter(df["labels"] + 1).items())))

train_df, temp_df = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["labels"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["labels"])
print(f"Tailles : entraînement {len(train_df)}, validation {len(val_df)}, test {len(test_df)}\n")

tok, model, device = predict_text.load_urgency_classifier(str(DOSSIER / "modele_sauvegarde"))


def brut(texte):
    entree = tok(texte, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        p = torch.softmax(model(**entree).logits, dim=-1)[0].numpy()
    return int(np.argmax(p)) + 1, p


def matrice(vrais, preds):
    m = np.zeros((5, 5), dtype=int)
    for v, p in zip(vrais, preds):
        m[v - 1][p - 1] += 1
    return m


def bilan(nom, vrais, preds):
    n = len(vrais)
    exact = sum(v == p for v, p in zip(vrais, preds))
    proche = sum(abs(v - p) <= 1 for v, p in zip(vrais, preds))
    danger_ok = sum((v >= 4) == (p >= 4) for v, p in zip(vrais, preds))
    fausses = sum(p >= 4 > v for v, p in zip(vrais, preds))
    manques = sum(v >= 4 > p for v, p in zip(vrais, preds))
    ndanger = sum(v >= 4 for v in vrais)
    print(f"  {nom:22} exact {exact}/{n} ({exact/n:.0%}) | ±1 {proche}/{n} | danger OK {danger_ok}/{n} "
          f"| fausses alertes {fausses} | dangers manqués {manques}/{ndanger} "
          f"| écart moyen {sum(abs(v-p) for v,p in zip(vrais,preds))/n:.2f}")


for nom_partie, partie in [("ENTRAÎNEMENT (phrases apprises)", train_df), ("VALIDATION", val_df), ("TEST", test_df)]:
    vrais = [int(l) + 1 for l in partie["labels"]]
    textes = list(partie["texte"])
    preds_brut, probas, sorties = [], [], []
    for t in textes:
        niv, p = brut(t)
        preds_brut.append(niv)
        probas.append(p)
        sorties.append(predict_text.predict_urgency(t, tok, model, device))
    preds_full = [s["urgency_level"] for s in sorties]
    print(f"== {nom_partie} ({len(partie)} phrases) ==")
    bilan("CamemBERT brut", vrais, preds_brut)
    bilan("predict_urgency (+règle)", vrais, preds_full)
    print("  Niveaux prédits (brut) :", dict(sorted(Counter(preds_brut).items())))
    print("  Matrice de confusion (lignes = vrai niveau 1..5, colonnes = prédit 1..5) :")
    for i, ligne in enumerate(matrice(vrais, preds_brut)):
        print(f"    vrai {i+1} : {list(ligne)}")
    nregle = sum(s["method"] != "CamemBERT" for s in sorties)
    print(f"  Phrases où la règle des mots d'alerte s'est déclenchée : {nregle}")
    if nom_partie != "ENTRAÎNEMENT (phrases apprises)":
        print("  Détail :")
        for t, v, pb, s, p in zip(textes, vrais, preds_brut, sorties, probas):
            marque = "OK " if s["urgency_level"] == v else "XX "
            print(f"    {marque} vrai {v} | prédit {s['urgency_level']} ({s['method']}, {s['score']:.2f}) "
                  f"| probas {np.round(p, 2).tolist()} | {t}")
        cas = []
        for i, (t, v, s) in enumerate(zip(textes, vrais, sorties), 1):
            cam = {k: (round(s[k], 4) if k == "score" else s[k])
                   for k in ("urgency_level", "score", "method", "critical_phrase")}
            cas.append({"id": i, "piege": "aucun", "description": f"{nom_partie.lower()} camarade",
                        "entree": {"transcription": t, "camembert": cam}, "attendu": {"niveau": v}})
        fichier = SORTIE / f"cas_camarade_{'test' if nom_partie == 'TEST' else 'validation'}.jsonl"
        with open(fichier, "w", encoding="utf-8") as f:
            for c in cas:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"  -> écrit {fichier}")
    print()
