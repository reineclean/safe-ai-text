# SAFE-AI Texte — Vérificateur LLM

Le vérificateur LLM relit une phrase transcrite et le résultat du module texte (règle des mots d'alerte + CamemBERT), puis donne le niveau d'urgence final, sur la même échelle de 1 à 5 :

`1 Faible`, `2 Faible à modéré`, `3 Modéré à préoccupant`, `4 Élevé`, `5 Critique`

CamemBERT juge les mots, pas le sens. Il voit un danger dans « mon chien s'appelle Danger », et il rate « il m'a dit qu'il allait revenir ce soir avec un couteau ». Le LLM **vérifie** sa décision : il la confirme si elle est juste, et la corrige sinon.

Le module comprend :

- Le vérificateur dans `src/arbitre.py` : vérification de l'alerte, départage entre deux niveaux voisins, garde-fou
- Le client du LLM local (Ollama, `qwen2.5:1.5b`) dans `src/llm_client.py`
- Le branchement sur le module texte de l'équipe dans `src/pont_camembert.py`
- Un lancement en ligne de commande dans `src/lancer.py`
- L'évaluation contre CamemBERT seul dans `src/evaluer.py`
- Quatre fichiers de cas, avec les vraies sorties de CamemBERT, et les résultats des évaluations

## Limite importante

C'est un prototype pédagogique. Le niveau donné est une sortie de modèle, pas un diagnostic, ni une preuve de danger, ni un appel des secours.

## État de l'intégration

La branche contient un vérificateur complet :

- vérification de la décision d'alerte de CamemBERT par le LLM ;
- départage quand CamemBERT hésite entre deux niveaux voisins ;
- secours : sans réponse du LLM, le niveau de CamemBERT est gardé ;
- garde-fou sur les appels à l'aide explicites ;
- outils d'évaluation sur des phrases mises de côté ;
- tests automatiques et intégration continue (CI) ;
- fiche du modèle ([MODEL_CARD.md](MODEL_CARD.md)) et règles de confidentialité ([PRIVACY.md](PRIVACY.md)).

Il **n'est pas validé pour un usage réel d'alerte ou de secours**. Le système n'appelle jamais les secours lui-même : un humain décide.

## Structure du projet

```text
LLM_texte/
├── data/
│   ├── cas_camarade_test.jsonl        # 21 phrases de test du dataset de l'équipe (mesure)
│   ├── cas_camarade_validation.jsonl  # 21 phrases de validation (réglage)
│   ├── cas_test.jsonl                 # 30 cas pièges (mesure)
│   ├── cas_reglage.jsonl              # 28 cas pièges (réglage)
│   └── exemple_entree.json
├── results/                           # évaluations enregistrées par src/evaluer.py
├── src/
│   ├── arbitre.py                     # vérificateur : enchaîne toutes les étapes
│   ├── config.py                      # réglages (modèle, seuils, délais)
│   ├── llm_client.py                  # appel à Ollama en local
│   ├── prompt.py                      # question posée au LLM et exemples
│   ├── schemas.py                     # lecture de l'entrée et des réponses du LLM
│   ├── verification.py                # confirmer ou corriger, départage
│   ├── regles.py                      # garde-fou et secours
│   ├── pont_camembert.py              # branchement sur predict_text.py
│   ├── lancer.py                      # ligne de commande
│   ├── exemple_integration.py
│   ├── evaluer.py
│   ├── sorties_camembert.py           # remplit les cas avec les sorties de CamemBERT
│   └── analyse_camembert.py
├── tests/
├── MODEL_CARD.md
├── PRIVACY.md
├── justifications.md
└── requirements.txt
```

## Démarrage rapide

```bash
cd LLM_texte
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows ; sous macOS ou Linux : source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
ollama pull qwen2.5:1.5b
python -m src.lancer --texte "Mon chien s'appelle Danger" --niveau 4 --score 0.62
```

La dernière commande donne le résultat de CamemBERT à la main (`--niveau`). Pour lancer le vrai CamemBERT, voir [Lancer la chaîne complète](#lancer-la-chaîne-complète).

## Prérequis

- Python 3.10 ou plus (testé avec Python 3.12)
- Windows, macOS ou Linux
- [Ollama](https://ollama.com) et le modèle `qwen2.5:1.5b` (environ 1 Go)
- 8 Go de mémoire suffisent, sans carte graphique
- Pour le vrai CamemBERT : l'environnement Python du module texte et son modèle entraîné (voir [`../camembert_ameliore/README.md`](../camembert_ameliore/README.md))
- Internet seulement pour installer Ollama et télécharger le modèle, la première fois

## Installation

Toutes les commandes se lancent depuis le dossier `LLM_texte`.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b
```

Le vérificateur n'utilise que la bibliothèque standard de Python : `requirements.txt` ne contient que `pytest`, pour les tests.

Pour lancer le vrai CamemBERT, utilisez plutôt l'environnement du module texte, qui contient torch et transformers. Le module texte est trouvé automatiquement dans le dossier voisin `../camembert_ameliore/`.

## Lancer la chaîne complète

### 1. Démarrer Ollama

Ollama démarre en général tout seul avec l'ordinateur. Sinon :

```bash
ollama serve
```

http://localhost:11434 doit répondre « Ollama is running ».

### 2. Analyser une phrase

Avec l'environnement du module texte activé :

```bash
python -m src.lancer --texte "Mon chien s'appelle Danger"
python -m src.lancer --texte "Il est toujours derrière moi" --historique "Un homme me suit depuis la gare"
python -m src.lancer --fichier data/exemple_entree.json
```

Sans `--niveau`, CamemBERT analyse d'abord la phrase, puis le LLM vérifie. `--sans-llm` garde le niveau de CamemBERT, pour comparer.

### 3. Brancher le vérificateur dans une application

```python
from src.arbitre import Arbitre
from src.pont_camembert import CamemBERT

camembert = CamemBERT()   # charge le modèle CamemBERT une seule fois
arbitre = Arbitre()       # LLM local via Ollama

resultat = camembert.analyser(phrase)                          # sortie de predict_urgency
decision = arbitre.arbitrer_texte(phrase, resultat, historique)
```

Exemple complet, sur une petite conversation : `python -m src.exemple_integration`.

## Contrat d'intégration

### Entrée

Le vérificateur prend la sortie de `predict_urgency` (module texte) **telle quelle** :

```json
{
  "transcription": "Mon chien s'appelle Danger, il est adorable",
  "historique": ["On parlait de nos animaux de compagnie"],
  "camembert": {
    "urgency_level": 4,
    "score": 0.58,
    "method": "CamemBERT",
    "critical_phrase": null,
    "probabilities": [0.05, 0.10, 0.12, 0.58, 0.15]
  }
}
```

- `camembert` : le dictionnaire renvoyé par `predict_urgency`. On peut aussi envoyer ce dictionnaire seul : la phrase est alors lue dans son champ `text`.
- `historique` : facultatif. Les 3 dernières phrases sont transmises au LLM.
- `probabilities` : facultatif. Sans lui, il n'y a pas de départage.
- Le niveau peut être `4`, `"4"`, `"4/5"` ou `"Élevé"`.

### Sortie

```json
{
  "niveau": 2,
  "libelle": "Faible à modéré",
  "danger": false,
  "niveau_camembert": 3,
  "correction": -1,
  "verdict": "corrigé",
  "justification": "CamemBERT disait 3, corrigé en 2 (pas de danger réel, comme l'indique CamemBERT ; entre 2 et 3, le LLM a choisi 2). Lecture du LLM : petite douleur sans gravité.",
  "verification": {"vrai_danger": false, "raison": "petite douleur sans gravité."},
  "departage": {"entre": [2, 3], "choix": 2},
  "source": "llm",
  "duree_s": 5.1
}
```

| Champ | Contenu |
|---|---|
| `niveau`, `libelle` | Niveau final, de 1 à 5, et son nom |
| `danger` | Vrai pour les niveaux 4 et 5, toujours recalculé à partir du niveau |
| `verdict` | `confirmé`, `corrigé`, ou `non vérifié` quand le LLM n'a pas répondu |
| `correction` | Niveau final moins niveau de CamemBERT |
| `verification` | Réponse brute du LLM. Sa `raison` aide à relire, mais la décision repose sur `vrai_danger` |
| `departage` | Les deux niveaux proposés et le choix du LLM (`null` s'il a mal répondu), ou `null` sans départage |
| `source` | `llm`, ou `camembert` quand le LLM n'a pas répondu. `+garde-fou` s'ajoute si le garde-fou a relevé le niveau |
| `avertissement` | Présent seulement si le LLM a échoué, avec la raison |

### Erreurs

| Situation | Comportement |
|---|---|
| Entrée invalide (pas de résultat CamemBERT, niveau hors échelle, phrase vide) | `ValueError` avec un message en français |
| Ollama arrêté, trop lent (plus de 60 s) ou modèle absent | Niveau de CamemBERT gardé, `verdict` « non vérifié », `avertissement` rempli |
| Réponse du LLM illisible | Même chose : niveau de CamemBERT gardé |

Le système ne reste jamais sans réponse, et **une panne ne crée jamais d'alerte** : elle laisse le niveau de CamemBERT.

## Traitement des résultats

| Niveau final | Comportement attendu de l'application |
|---|---|
| 1 ou 2 | Pas d'alerte |
| 3 | Situation à surveiller : la signaler sans alerter |
| 4 | Afficher une alerte ; un humain confirme |
| 5 | Alerte prioritaire ; un humain décide d'appeler les secours |

Un `verdict` « non vérifié » doit être affiché comme tel : le LLM n'a pas relu la phrase.

L'application doit garder, si l'usage est autorisé :

- la phrase, son horodatage et l'historique transmis ;
- la sortie de CamemBERT et la décision complète du vérificateur ;
- les versions des modèles (CamemBERT, `qwen2.5:1.5b`) ;
- la décision de l'humain et sa raison.

Les choix du vérificateur (question posée, niveaux 1 et 4, garde-fou, départage, taille du modèle) sont expliqués dans [justifications.md](justifications.md). Pour l'usage prévu et les risques, voir [MODEL_CARD.md](MODEL_CARD.md). Pour les données, voir [PRIVACY.md](PRIVACY.md).

## Ordre de décision

1. **Vérification de l'alerte.** Le LLM répond à une seule question : « une personne réelle est-elle en danger ou a-t-elle besoin d'aide en ce moment ? ». Il ne voit pas le niveau de CamemBERT, et ne peut donc pas être influencé par lui.

   | CamemBERT | LLM : « vrai danger ? » | Résultat |
   |---|---|---|
   | alerte (4 ou 5) | oui | niveau de CamemBERT **confirmé** |
   | pas d'alerte (1 à 3) | non | niveau de CamemBERT **confirmé** |
   | alerte (4 ou 5) | non (film, nom, négation, passé, expression…) | **alerte levée** : niveau 1 |
   | pas d'alerte (1 à 3) | oui (danger dit avec des mots ordinaires) | **alerte déclenchée** : niveau 4 |

2. **Départage.** Si le niveau est confirmé mais que CamemBERT hésitait entre deux niveaux voisins, du même côté du seuil d'alerte et à moins de 0,15 d'écart, le LLM choisit entre les deux.
3. **Secours.** Sans réponse valable du LLM, le niveau de CamemBERT est gardé.
4. **Garde-fou.** Une phrase avec un appel à l'aide explicite (« au secours », « à l'aide ! », « appelez le SAMU »…) ne descend jamais sous le niveau 3. Le garde-fou peut seulement relever un niveau, et il ignore les expressions banales (« au feu rouge », « à l'aide d'un tournevis »).

## Évaluer le vérificateur

Après chaque entraînement de CamemBERT, recalculez ses sorties dans les fichiers de cas (environnement du module texte) :

```bash
python -m src.sorties_camembert --cas data/cas_test.jsonl
python -m src.sorties_camembert --cas data/cas_camarade_test.jsonl --sans-controle
```

Puis comparez CamemBERT seul et CamemBERT + vérificateur (Ollama doit tourner) :

```bash
python -m src.evaluer --cas data/cas_camarade_test.jsonl --detail
```

Le bilan est enregistré dans `results/`.

| Fichier | Contenu | Sert à |
|---|---|---|
| `data/cas_camarade_test.jsonl` | Les 21 phrases de test du dataset de l'équipe, mises de côté par `train.py` | **Mesure** |
| `data/cas_test.jsonl` | 30 cas pièges : noms, films, jeux, négations, expressions, contexte, dangers sans mot d'alerte | **Mesure** |
| `data/cas_camarade_validation.jsonl` | Les 21 phrases de validation | Réglage |
| `data/cas_reglage.jsonl` | 28 autres cas pièges | Réglage |

On règle sur les fichiers de réglage, puis on mesure **une seule fois** sur les fichiers de test. Sinon, le score finit par refléter des réponses apprises par cœur.

## Résultats mesurés

Mesurés une seule fois, le 20 décembre 2026, avec `qwen2.5:1.5b` sur un portable sans carte graphique.

**Les 21 phrases de test du dataset de l'équipe**

| Méthode | Niveau exact | ±1 niveau | Danger correct | Fausses alertes | Dangers manqués |
|---|---:|---:|---:|---:|---:|
| Travail d'origine (CamemBERT seul) | 10/21 | 18/21 | 17/21 | 2 | 2 |
| CamemBERT amélioré seul | **15/21** | 20/21 | 18/21 | 2 | 1 |
| **CamemBERT amélioré + vérificateur** | **15/21** | 19/21 | **19/21** | 2 | **0** |

**Les 30 cas pièges**

| Méthode | Niveau exact | ±1 niveau | Danger correct | Fausses alertes | Dangers manqués |
|---|---:|---:|---:|---:|---:|
| Travail d'origine (CamemBERT seul) | 11/30 | 18/30 | 18/30 | 9 | 3 |
| CamemBERT amélioré seul | 14/30 | 23/30 | 21/30 | 3 | 6 |
| **CamemBERT amélioré + vérificateur** | **16/30** | **26/30** | **24/30** | 5 | **1** |

- **Apport propre du LLM**, avec le même CamemBERT, sur les 51 phrases de test : niveau exact de 29 à 31, bonne décision danger / pas danger de 39 à 43, dangers manqués de 7 à 1. En contrepartie, 2 fausses alertes de plus (de 5 à 7).
- **Erreurs qui restent :**
  - des situations seulement inquiétantes (niveau 3) passent en alerte : « je meurs de chaud », dispute de voisins, enfant injoignable, malaise léger ;
  - « J'ai avalé toute la boîte de médicaments » n'est pas vu comme un danger ;
  - « Il est derrière toi avec un couteau », juste après « on regarde un film d'horreur », reste en alerte.
- **Échantillons petits :** une phrase pèse 3 à 5 points. Les 58 cas pièges ont été écrits par un assistant IA (Claude) et sont à relire par l'équipe. Les résultats sur ces cas sont sans doute optimistes.
- **Temps :** environ 4 s par phrase, un peu plus avec départage, et plus pour la première phrase, le temps de charger le modèle.

## Lancer les tests

```bash
python -m pytest -q
python -m compileall -q src tests
```

Les tests utilisent un faux LLM : ils ne demandent ni Ollama ni CamemBERT.

## Réglages

Chaque réglage de `src/config.py` peut être changé par une variable d'environnement :

| Variable | Défaut | Rôle |
|---|---|---|
| `SAFEAI_MODELE` | `qwen2.5:1.5b` | Modèle Ollama (aussi `--modele` en ligne de commande) |
| `SAFEAI_OLLAMA_URL` | `http://localhost:11434` | Adresse d'Ollama, toujours en local |
| `SAFEAI_DELAI` | `60` | Temps maximum de réponse du LLM, en secondes |
| `SAFEAI_CONTEXTE` | `4096` | Taille du contexte demandée à Ollama |
| `SAFEAI_MARGE_DEPARTAGE` | `0.15` | Écart de probabilité sous lequel CamemBERT « hésite » |
| `SAFEAI_CAMEMBERT_DIR` | `../camembert_ameliore` | Dossier qui contient `predict_text.py` |
| `SAFEAI_CAMEMBERT_MODELE` | `modele_sauvegarde/` de ce dossier | Dossier du modèle CamemBERT entraîné |

## Dépannage

**`Ollama injoignable ou trop lent (…). Est-il lancé ?`**  
Démarrez Ollama (`ollama serve`) et vérifiez http://localhost:11434. La première phrase est plus lente : Ollama charge le modèle en mémoire.

**`Ollama a refusé la requête (404) … Le modèle « qwen2.5:1.5b » est-il installé ?`**  
Lancez `ollama pull qwen2.5:1.5b`.

**`ModuleNotFoundError: No module named 'src'`**  
Lancez les commandes depuis le dossier `LLM_texte`, avec `python -m src.<script>` et non `python src/<script>.py`.

**`CamemBERT indisponible (…)`** ou **`No module named 'torch'`**  
Activez l'environnement du module texte, ou donnez le niveau à la main avec `--niveau`.

**`predict_text.py introuvable dans « … »`**  
Indiquez le dossier du module texte avec la variable `SAFEAI_CAMEMBERT_DIR`.

**`Les cas […] n'ont pas de résultat CamemBERT`**  
Lancez d'abord `python -m src.sorties_camembert` sur ce fichier de cas.

## Ce qui reste à faire

- **Nouvelles phrases de test écrites par l'équipe**, que ni CamemBERT ni le LLM n'ont jamais vues. C'est le seul moyen de confirmer ces chiffres et de corriger, sans tricher, la dernière faiblesse : les situations de niveau 3 classées en alerte.
- **Relecture par l'équipe** des niveaux attendus des 58 cas pièges et des 341 phrases ajoutées à l'entraînement de CamemBERT.
- **Affinage LoRA** du LLM sur la question « vrai danger ? » : il faut quelques centaines de phrases annotées, et une carte graphique aide beaucoup.
- **Modèle plus gros :** `qwen2.5:3b` n'apporte rien sur ce portable (voir [justifications.md](justifications.md)). Un 7b demanderait une carte graphique ou 16 Go de mémoire.

## Avant une intégration réelle

1. Faire relire par l'équipe toutes les données écrites par l'assistant IA.
2. Mesurer le système sur de nouvelles phrases, écrites et annotées par l'équipe.
3. Mesurer les fausses alertes et les dangers manqués avec de vraies transcriptions Whisper : accents, bruit, phrases coupées.
4. Désigner qui relit les alertes, et comment il décide.
5. Informer les personnes enregistrées et obtenir leur accord (voir [PRIVACY.md](PRIVACY.md)).
6. Noter les versions des modèles utilisés (CamemBERT, `qwen2.5:1.5b`) avec chaque décision.
7. Surveiller les pannes du LLM (verdicts « non vérifié ») et le temps de réponse.
8. Garder le système désactivé par défaut tant que ces points ne sont pas réglés.
