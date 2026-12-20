# SAFE-AI — Vérificateur LLM (texte + CamemBERT)

## Rôle du module

Décision de l'équipe (décembre 2026) : **l'analyse du ton de la voix n'est plus utilisée**. Le module reçoit seulement la phrase transcrite et le résultat de CamemBERT.

```
Audio ──► Whisper ──► phrase transcrite ──► module texte (predict_text.py) ──► niveau 1 à 5 ──┐
                            │                 règle des mots d'alerte + CamemBERT              │
                            └──────────────────────────────────────────────────────────────────┤
                                                                                               ▼
                                                                 VÉRIFICATEUR LLM (ce dossier)
                                                                                               ▼
                                                       niveau final 1 à 5 + danger + justification
```

CamemBERT juge les mots, pas le sens. Il voit un danger dans « dans ce jeu, il faut sauver les habitants d'un immeuble en feu ». À l'inverse, il rate des dangers dits avec des mots simples, comme « il m'a dit qu'il allait revenir ce soir avec un couteau ».

Le LLM lit la phrase, et les phrases précédentes s'il y en a. Il **vérifie** le résultat de CamemBERT : si c'est juste, il le confirme ; sinon, il le corrige.

Tout tourne en local : le LLM est exécuté par **Ollama** sur l'ordinateur, et rien n'est envoyé sur Internet.

## Comment le LLM vérifie

**1. Vérification de l'alerte.** Le LLM ne donne pas de note. Il répond à une seule question : **« une personne réelle est-elle en danger ou a-t-elle besoin d'aide en ce moment ? »**. Il ne voit pas le niveau de CamemBERT, et ne peut donc pas être influencé par lui. Sa réponse est comparée à la décision d'alerte de CamemBERT (alerte = niveau 4 ou 5) :

| CamemBERT | LLM : « vrai danger ? » | Résultat |
|---|---|---|
| alerte (4 ou 5) | oui | niveau de CamemBERT **confirmé** |
| pas d'alerte (1 à 3) | non | niveau de CamemBERT **confirmé** |
| alerte (4 ou 5) | non (film, nom, négation, passé, expression…) | **alerte levée** : niveau 1 |
| pas d'alerte (1 à 3) | oui (danger dit avec des mots ordinaires) | **alerte déclenchée** : niveau 4 |

**2. Départage entre deux niveaux voisins** (ajouté le 20/12/2026). Quand le niveau de CamemBERT est confirmé mais que CamemBERT hésitait, le LLM choisit entre les deux niveaux, d'après une courte description de chaque niveau tirée du dataset de l'équipe. CamemBERT hésite quand ses deux niveaux les plus probables sont voisins, du même côté du seuil d'alerte, et à moins de 0,15 d'écart (`MARGE_DEPARTAGE`). Cela ne demande qu'un second appel au LLM, et seulement pour ces phrases-là.

**Pourquoi ce découpage ?** Plusieurs façons de faire ont été essayées, dans l'ordre :
1. **LLM juge** (18/12) : le LLM redonnait un niveau de 1 à 5. Avec `qwen2.5:1.5b`, il se contredisait et abîmait les bons résultats de CamemBERT : 5/21 au lieu de 10/21 sur les phrases de test de la camarade.
2. **Quatre questions oui / non** (irréel ? problème ? danger ? vie en danger ?) : le LLM se contredisait d'une question à l'autre.
3. **Une seule question** (19/12) : sur les phrases de réglage, le LLM répond « oui » aux 17 vrais dangers et « non » à toutes les phrases de fiction, de noms et de vie courante. C'est la vérification actuelle.
4. **Départage** (20/12) : choisir entre DEUX niveaux voisins est bien plus facile que choisir parmi cinq. Sur les 49 phrases de réglage, le niveau exact passe de 42 à 43 avec le CamemBERT actuel, et de 37 à 41 avec le précédent. Après une alerte levée ou déclenchée, on ne départage pas : le LLM choisissait trop souvent 5 au lieu de 4.

**Modèle plus gros (`qwen2.5:3b`), essayé le 20/12 :** pas mieux que `qwen2.5:1.5b` sur ce portable, et environ 50 % plus lent.
- Avec le prompt actuel, il voit du danger partout : « le portail électrique ne s'ouvre plus » passe en alerte, et il fait 14/21 au lieu de 17/21 sur la validation de la camarade.
- Avec un prompt adapté, il égale le 1,5b sans le dépasser.
- Pour le départage, il fait +1 au lieu de +2.

Le 1,5b reste donc le modèle par défaut. Le 3b reste installé (`ollama rm qwen2.5:3b` libère 1,9 Go).

## Format d'entrée

Le module prend la sortie de `predict_urgency` du module texte **telle quelle** :

```json
{
  "transcription": "Mon chien s'appelle Danger, il est adorable",
  "historique": ["On parlait de nos animaux de compagnie"],
  "camembert": {"urgency_level": 4, "score": 0.58, "method": "CamemBERT", "critical_phrase": null,
                "probabilities": [0.05, 0.1, 0.12, 0.58, 0.15]}
}
```

- `camembert` : le dictionnaire renvoyé par `predict_urgency`. On peut aussi envoyer ce dictionnaire seul : la phrase est alors lue dans son champ `text`. Sans `probabilities`, il n'y a pas de départage.
- `historique` : facultatif. Les 3 dernières phrases sont transmises au LLM.
- Le niveau peut être `4`, `"4"`, `"4/5"` ou `"Élevé"`.

Depuis Python :

```python
from arbitre import Arbitre
from predict_text import load_urgency_classifier, predict_urgency   # module texte de l'équipe

tokenizer, model, device = load_urgency_classifier("./modele_sauvegarde")
arbitre = Arbitre()

resultat = predict_urgency(phrase, tokenizer, model, device)
decision = arbitre.arbitrer_texte(phrase, resultat, historique)
```

`pont_camembert.py` fait déjà ce branchement (voir `exemple_integration.py`).

## Format de sortie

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

- `niveau` : même échelle que CamemBERT. 1 Faible, 2 Faible à modéré, 3 Modéré à préoccupant, 4 Élevé, 5 Critique.
- `danger` : vrai pour les niveaux 4 et 5. Il est toujours recalculé à partir du niveau.
- `verdict` : `confirmé`, `corrigé`, ou `non vérifié` quand le LLM n'a pas répondu.
- `correction` : niveau final moins niveau de CamemBERT.
- `verification` : la réponse brute du LLM. Sa `raison` aide à relire, mais elle n'est pas toujours pertinente : la décision repose sur `vrai_danger`.
- `departage` : les deux niveaux proposés et le choix du LLM (`null` s'il a mal répondu), ou `null` s'il n'y a pas eu de départage.
- `source` : `llm`, ou `camembert` quand le LLM n'a pas répondu. `+garde-fou` s'ajoute si le garde-fou a relevé le niveau.
- `avertissement` : présent seulement si le LLM a échoué, avec la raison.

## Ordre de décision

1. **LLM** : il lit la phrase et les phrases précédentes, et répond à la question « vrai danger ? ».
2. **Vérification** (`arbitre/verification.py`) : la réponse confirme ou corrige la décision d'alerte de CamemBERT (tableau plus haut).
3. **Départage** : si le niveau est confirmé et que CamemBERT hésitait entre deux niveaux voisins, le LLM choisit. S'il répond de travers, le niveau de CamemBERT est gardé.
4. **Secours** : si Ollama ne répond pas, dépasse 60 s ou renvoie un JSON invalide, **on garde le niveau de CamemBERT**. Le système ne reste jamais sans réponse.
5. **Garde-fou**, appliqué à toute décision : si la phrase contient un appel à l'aide explicite (« au secours », « à l'aide ! », « aidez-moi », « au feu ! », « appelez le SAMU »…), le niveau ne descend jamais sous **3**. Le garde-fou ne peut que relever un niveau.

Le garde-fou ignore les expressions banales : « au feu rouge », « feu d'artifice », « à l'aide d'un tournevis », « aidez-moi à porter ce carton », « je meurs de faim ». Ce choix est assumé : « Dans le film, l'héroïne crie au secours » finira à 3 au lieu de 1. Une fausse alerte coûte moins cher qu'une détresse manquée.

## Installation

1. **Python 3.10 ou plus** et **Ollama** (https://ollama.com), puis une fois : `ollama pull qwen2.5:1.5b`.
2. **Tests** : `pip install pytest`. Le module lui-même n'a besoin que de la bibliothèque standard.
3. **CamemBERT** (seulement pour le lancer pour de vrai) : l'environnement Python du module texte, avec torch et transformers, et son modèle entraîné. Voir le README du module texte (dossier `camembert_ameliore/` du dépôt). Le module texte est trouvé automatiquement dans le dossier voisin `camembert_ameliore/`.

   Sous Windows, si l'installation de torch échoue à cause d'un chemin trop long, créez l'environnement dans un dossier au chemin plus court.

Pour changer de modèle LLM : `--modele qwen2.5:3b`, ou la variable d'environnement `SAFEAI_MODELE`. Le dossier du module texte se règle avec `SAFEAI_CAMEMBERT_DIR`, la marge de départage avec `SAFEAI_MARGE_DEPARTAGE`.

## Utilisation

Toutes les commandes se lancent **depuis le dossier `LLM_texte`**.

```
python -m pytest                                                   # tests (faux LLM, sans CamemBERT)
python lancer.py --texte "Mon chien s'appelle Danger" --niveau 4 --score 0.62
python lancer.py --fichier data/exemple_entree.json
python evaluer.py --detail                                         # CamemBERT seul contre CamemBERT + vérificateur
python evaluer.py --cas data/cas_camarade_test.jsonl --detail      # sur les phrases de test de la camarade
```

Avec le vrai CamemBERT, en lançant ces commandes avec le Python de l'environnement CamemBERT (environnement activé) :

```
python lancer.py --texte "Mon chien s'appelle Danger"
python exemple_integration.py
python outils\sorties_camembert.py --cas data\cas_test.jsonl     # après chaque entraînement
python outils\sorties_camembert.py --cas data\cas_camarade_test.jsonl --sans-controle
python outils\analyse_camembert.py ..\camembert_ameliore <dossier de sortie>
```

## Évaluation

Quatre fichiers de cas, chacun avec les **vraies sorties** de CamemBERT (champ `camembert`, recalculé par `outils/sorties_camembert.py` après chaque entraînement) :

| Fichier | Contenu | Sert à |
|---|---|---|
| `data/cas_camarade_test.jsonl` | les 21 phrases de test de la camarade (mises de côté par son `train.py`) | **mesure** : la plus juste pour CamemBERT |
| `data/cas_test.jsonl` | 30 cas pièges : noms, films, jeux, négations, expressions, contexte, dangers sans mot d'alerte | **mesure** du rôle du LLM |
| `data/cas_camarade_validation.jsonl` | ses 21 phrases de validation | réglage |
| `data/cas_reglage.jsonl` | 28 autres cas pièges | réglage |

On règle sur les fichiers de réglage, puis on mesure **une seule fois** sur les fichiers de test. Sinon, on finit par apprendre les réponses par cœur et le score ne veut plus rien dire.

⚠️ Les 58 cas pièges et leurs niveaux attendus ont été écrits par l'assistant : **c'est un brouillon, à relire par l'équipe.** Comme le vérificateur a été conçu par le même auteur, ses résultats sur ces cas sont sans doute optimistes. Les phrases de la camarade, elles, viennent de son dataset.

## Résultats du 20 décembre 2026 (`qwen2.5:1.5b`, portable sans carte graphique)

Trois versions de CamemBERT :
- **origine** : code et réglages de la camarade ;
- **19/12** : nouveaux réglages d'entraînement et 163 phrases ajoutées ;
- **actuel** : 341 phrases ajoutées et règle des mots d'alerte corrigée (voir le README du module texte, `camembert_ameliore/`).

La version actuelle a été choisie sur les phrases de réglage. Mesures faites une seule fois, après le réglage.

**Ses 21 phrases de test**

| Méthode | Niveau exact | ±1 niveau | Danger correct | Fausses alertes | Dangers manqués |
|---|---|---|---|---|---|
| Son travail d'origine (CamemBERT seul) | 10/21 | 18/21 | 17/21 | 2 | 2 |
| CamemBERT 19/12 + vérificateur (19/12) | 13/21 | 21/21 | 18/21 | 3 | 0 |
| CamemBERT actuel seul | **15/21** | 20/21 | 18/21 | 2 | 1 |
| **CamemBERT actuel + vérificateur + départage** | **15/21** | 19/21 | **19/21** | 2 | **0** |

**Les 30 cas pièges**

| Méthode | Niveau exact | ±1 niveau | Danger correct | Fausses alertes | Dangers manqués |
|---|---|---|---|---|---|
| Son travail d'origine (CamemBERT seul) | 11/30 | 18/30 | 18/30 | 9 | 3 |
| CamemBERT 19/12 + vérificateur (19/12) | 14/30 | 23/30 | 25/30 | 4 | 1 |
| CamemBERT actuel seul | 14/30 | 23/30 | 21/30 | 3 | 6 |
| **CamemBERT actuel + vérificateur + départage** | **16/30** | **26/30** | 24/30 | 5 | **1** |

Réglage, pour mémoire (CamemBERT actuel, 49 phrases) : CamemBERT seul 32/49, avec le LLM 43/49.

**Lecture honnête**
- **Par rapport au travail d'origine :** sur ses phrases de test, le système passe de 10/21 à 15/21 en niveau exact, et de 2 dangers manqués à 0. Sur les pièges, il passe de 11/30 à 16/30, et de 9 fausses alertes à 5.
- **Apport propre du LLM, avec le même CamemBERT actuel :**
  - sur les 51 phrases de test, le niveau exact passe de 29 à 31, la bonne décision danger / pas danger de 39 à 43, et les dangers manqués de 7 à 1 ;
  - en contrepartie, 2 fausses alertes de plus (5 à 7).
- **Ce qui vient de CamemBERT, ce qui vient du LLM :** le gain en niveau exact sur ses phrases (13 → 15) vient de CamemBERT, grâce aux 341 phrases ajoutées. Le LLM y apporte la détection des dangers. Le départage n'a servi qu'une fois sur les phrases de test, et son gain ne se voit que sur les phrases de réglage.
- **Erreurs qui restent :**
  - Le LLM classe encore en alerte des situations seulement inquiétantes (niveau 3) : « je meurs de chaud », dispute de voisins, enfant injoignable, malaise léger.
  - « J'ai avalé toute la boîte de médicaments » : le danger n'est toujours pas vu.
  - « Il est derrière toi avec un couteau », juste après « on regarde un film d'horreur » : l'alerte reste.
- **Échantillons petits :** 21 et 30 phrases, une phrase pèse 3 à 5 points.
- **Temps :** environ 4 s par phrase.

## Ce qui reste à faire

- **Nouvelles phrases de test écrites par l'équipe**, que ni CamemBERT ni le LLM n'ont jamais vues. C'est le seul moyen de confirmer ces chiffres et de régler la dernière faiblesse (les situations de niveau 3 classées en alerte) sans tricher.
- **Relecture par l'équipe** : niveaux attendus des 58 cas pièges et des 341 phrases de `dataset_complement.csv`.
- **D — affinage LoRA** du LLM sur la question « vrai danger ? » : il faut quelques centaines de phrases annotées, et une carte graphique aide beaucoup.
- **B — modèle plus gros :** le 3b n'apporte rien sur ce portable. Un 7b demanderait une carte graphique ou 16 Go de mémoire.
- **Faire relire par la camarade** les modifications de son module (branche `llm-plus-camembert-ameliore` du dépôt `safe-ai-text`).

## Améliorer le module

Modifiez la question ou les exemples dans `arbitre/prompt.py`, ou les règles dans `arbitre/verification.py`. Comparez d'abord sur `data/cas_reglage.jsonl` et `data/cas_camarade_validation.jsonl`, puis mesurez une seule fois sur les fichiers de test. Les exemples du prompt ne doivent jamais reprendre des phrases des fichiers de cas : un test automatique le vérifie.

## Limites

- Prototype pédagogique : aucun diagnostic médical, **aucun appel automatique des secours**. Le module affiche une alerte, un humain décide.
- `qwen2.5:1.5b` est un petit modèle : il rate encore des dangers évidents pour un humain (surdose de médicaments), il s'alarme parfois pour des situations seulement inquiétantes, et sa `raison` peut être fausse.
- Comptez environ 4 s par phrase sur un portable sans carte graphique, un peu plus quand il y a départage, et plus pour la première phrase, le temps de charger le modèle. Appelez le module une fois par phrase terminée.
