# SAFE-AI Texte

SAFE-AI Texte analyse une phrase transcrite depuis l'audio et estime un niveau d'urgence de 1 à 5 :

`1 Faible`, `2 Faible à modéré`, `3 Modéré à préoccupant`, `4 Élevé`, `5 Critique`

Le projet comprend :

- Le module texte dans `camembert_ameliore/` : une règle de mots d'alerte et un modèle CamemBERT fine-tuné
- Le vérificateur LLM dans `LLM_texte/` : un petit LLM local relit la phrase et confirme ou corrige le résultat de CamemBERT
- Des phrases d'évaluation, avec les vraies sorties de CamemBERT, et les résultats des évaluations
- Des tests automatiques, une fiche du modèle et des règles de confidentialité

## Limite importante

C'est un prototype pédagogique. Le niveau donné est une sortie de modèle, pas un diagnostic, ni une preuve de danger, ni un appel des secours.

## État de l'intégration

La branche contient une chaîne complète, de la phrase au niveau final :

```text
phrase ──► camembert_ameliore (predict_text.py) ──► niveau 1 à 5 + avis du modèle
                                                        │
                                                        ▼
                                  LLM_texte (vérificateur) ──► niveau final + justification
```

- CamemBERT juge les mots ; le LLM vérifie le sens (« mon chien s'appelle Danger » n'est pas un danger).
- Tout tourne en local, sans carte graphique : aucune phrase ne quitte l'ordinateur.
- Si le LLM ne répond pas, le niveau de CamemBERT est gardé.

Le système **n'est pas validé pour un usage réel d'alerte ou de secours**. Il n'appelle jamais les secours lui-même : un humain décide.

## Structure du projet

```text
safe-ai-text/
├── camembert_ameliore/        # module texte : règle des mots d'alerte + CamemBERT
│   ├── predict_text.py
│   ├── train.py
│   ├── dataset_urgence_etendu.csv
│   ├── dataset_complement.csv
│   ├── evaluation_test.json
│   ├── requirements.txt
│   └── README.md
├── LLM_texte/                 # vérificateur LLM
│   ├── data/
│   ├── results/
│   ├── src/
│   ├── tests/
│   ├── MODEL_CARD.md
│   ├── PRIVACY.md
│   ├── justifications.md
│   ├── requirements.txt
│   └── README.md
└── README.md
```

## Démarrage rapide

```bash
cd camembert_ameliore
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows ; sous macOS ou Linux : source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r ../LLM_texte/requirements.txt
python train.py
cd ../LLM_texte
ollama pull qwen2.5:1.5b
python -m pytest -q
python -m src.lancer --texte "Mon chien s'appelle Danger"
```

`python train.py` crée le modèle CamemBERT (440 Mo, non versionné), en 20 à 30 minutes sans carte graphique.

## Prérequis

- Python 3.10 ou plus (testé avec Python 3.12)
- Windows, macOS ou Linux
- [Ollama](https://ollama.com) et le modèle `qwen2.5:1.5b` (environ 1 Go)
- 8 Go de mémoire suffisent, sans carte graphique
- Internet la première fois, pour télécharger `camembert-base`, Ollama et `qwen2.5:1.5b`

## Installation

Un seul environnement Python sert aux deux modules. Le détail est dans chaque README :

- [`camembert_ameliore/README.md`](camembert_ameliore/README.md) : environnement, PyTorch, entraînement du modèle ;
- [`LLM_texte/README.md`](LLM_texte/README.md) : Ollama, lancement de la chaîne complète, réglages.

## Contrat d'intégration

L'application donne la phrase transcrite et, si elle les a, les phrases précédentes :

```python
from src.arbitre import Arbitre
from src.pont_camembert import CamemBERT

camembert = CamemBERT()
arbitre = Arbitre()

decision = arbitre.arbitrer_texte(phrase, camembert.analyser(phrase), historique)
```

Elle reçoit le niveau final, `danger` (vrai pour 4 et 5), le `verdict` (`confirmé`, `corrigé` ou `non vérifié`) et une justification. Le format complet, les erreurs et le comportement attendu pour chaque niveau sont dans [`LLM_texte/README.md`](LLM_texte/README.md#contrat-dintégration).

## Résultats

Mesurés une seule fois, le 20 décembre 2026, sur des phrases qui n'ont servi ni à l'entraînement ni aux réglages. Un niveau est « danger » à partir de 4.

| Version | Test du dataset (21) : niveau exact | Danger correct | Cas pièges (30) : niveau exact | Danger correct |
|---|---:|---:|---:|---:|
| Version d'origine (branche `feature/safe-ai-improvements`) | 10 | 17 | 11 | 18 |
| **CamemBERT amélioré + vérificateur LLM** | **15** | **19** | **16** | **24** |

Sur ces 51 phrases, les dangers manqués passent de 5 à 1. Les échantillons sont petits, et les cas pièges ont été écrits par un assistant IA : le détail et les limites sont dans le README de chaque module.

## Lancer les tests

```bash
cd LLM_texte
python -m pytest -q
python -m compileall -q src tests
```

## Documentation

- [Fiche du modèle](LLM_texte/MODEL_CARD.md) : usage prévu, évaluation, risques, cas d'échec
- [Confidentialité et données](LLM_texte/PRIVACY.md)
- [Justification des choix du vérificateur](LLM_texte/justifications.md)

## Avant une intégration réelle

1. Faire relire par l'équipe les données écrites par l'assistant IA : 341 phrases d'entraînement et 58 cas pièges.
2. Mesurer le système sur de nouvelles phrases, écrites et annotées par l'équipe, et sur de vraies transcriptions Whisper.
3. Désigner qui relit les alertes, et comment il décide.
4. Informer les personnes enregistrées et obtenir leur accord.
5. Garder le système désactivé par défaut tant que ces points ne sont pas réglés.

La liste complète est dans [`LLM_texte/README.md`](LLM_texte/README.md#avant-une-intégration-réelle).
