# SAFE-AI Texte — Module CamemBERT amélioré

Ce module analyse une phrase (transcrite depuis l'audio ou saisie directement) et estime un niveau d'urgence de 1 à 5 :

`1 Faible`, `2 Faible à modéré`, `3 Modéré à préoccupant`, `4 Élevé`, `5 Critique`

Il combine un **filet de sécurité par mots-clés critiques**, qui donne le niveau 5 immédiatement, et un **modèle CamemBERT fine-tuné** pour les situations plus nuancées. La captation micro et la transcription sont gérées en amont par un autre module du projet.

Le module comprend :

- L'analyse d'une phrase dans `predict_text.py` : fonction `predict_urgency`, ligne de commande et mode interactif
- Le fine-tuning de `camembert-base` et son évaluation dans `train.py`
- Le dataset de l'équipe (`dataset_urgence_etendu.csv`, 139 phrases)
- 341 phrases ajoutées à l'entraînement seulement (`dataset_complement.csv`)
- Les métriques du modèle actuel sur le jeu de test (`evaluation_test.json`)

## Limite importante

C'est un prototype pédagogique. Le niveau donné est une sortie de modèle, pas un diagnostic, ni une preuve de danger, ni un appel des secours.

## État de l'intégration

Le module est complet et branché sur le vérificateur LLM ([`../LLM_texte/`](../LLM_texte/)) :

- règle des mots d'alerte et modèle CamemBERT fine-tuné ;
- avis du modèle sur chacun des 5 niveaux (`probabilities`), utilisé par le vérificateur ;
- entraînement corrigé et 341 phrases ajoutées (voir [Améliorations des 19 et 20 décembre 2026](#améliorations-des-19-et-20-décembre-2026)) ;
- code nettoyé, avec un découpage des données identique à celui d'origine.

Il **n'est pas validé pour un usage réel d'alerte ou de secours**. CamemBERT juge les mots, pas le sens : il se trompe sur un nom propre (« mon chien s'appelle Danger »), une fiction ou une négation. Le vérificateur LLM relit donc son résultat, et un humain décide.

## Structure du projet

```text
camembert_ameliore/
├── predict_text.py             # analyse d'une phrase : predict_urgency, ligne de commande, mode interactif
├── train.py                    # fine-tuning de CamemBERT et évaluation sur le jeu de test
├── dataset_urgence_etendu.csv  # dataset de l'équipe (colonnes : texte, label de 1 à 5)
├── dataset_complement.csv      # 341 phrases ajoutées uniquement à l'entraînement
├── evaluation_test.json        # métriques sur le jeu de test (écrit par train.py)
├── requirements.txt            # dépendances Python (hors PyTorch)
└── modele_sauvegarde/          # modèle entraîné (écrit par train.py, non versionné)
```

## Démarrage rapide

```bash
cd camembert_ameliore
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows ; sous macOS ou Linux : source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python train.py
python predict_text.py "Au secours, il y a quelqu'un qui force la porte !"
```

Le modèle entraîné (440 Mo) n'est pas dans le dépôt : `python train.py` le crée dans `modele_sauvegarde/`.

## Prérequis

- Python 3.10 ou plus (testé avec Python 3.12)
- Windows, macOS ou Linux
- 8 Go de mémoire suffisent, sans carte graphique
- Environ 3 Go d'espace disque pour l'environnement et le modèle
- Internet la première fois, pour télécharger `camembert-base`

## Installation

Toutes les commandes se lancent depuis le dossier `camembert_ameliore`.

1. **Créer et activer l'environnement virtuel :**
   ```bash
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   Le préfixe `(.venv)` doit apparaître au début de la ligne du terminal.
2. **Installer PyTorch.** Sans carte graphique, la version CPU suffit et elle est plus légère :
   ```bash
   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
   Avec une carte graphique NVIDIA, suivez les instructions de https://pytorch.org.
3. **Installer les autres dépendances :**
   ```bash
   python -m pip install -r requirements.txt
   ```

Ce même environnement sert à lancer la chaîne complète avec le vérificateur LLM.

## Entraîner le modèle

À lancer avant la première utilisation, et après chaque modification des données :

```bash
python train.py
```

`train.py` nettoie les données et sépare `dataset_urgence_etendu.csv` en entraînement (70 %), validation (15 %) et test (15 %). Il ajoute `dataset_complement.csv` à l'entraînement seulement, fine-tune `camembert-base`, puis évalue le modèle sur le jeu de test. Il écrit :

- `modele_sauvegarde/` : le meilleur modèle et son tokenizer ;
- `evaluation_test.json` : les métriques sur le jeu de test.

Options : `--lr 4e-5` (taux d'apprentissage), `--epochs 20` (maximum, avec arrêt anticipé), `--sans-complement`.

## Analyser une phrase

```bash
python predict_text.py "Au secours, il y a quelqu'un qui force la porte !"
```

Sans argument, le mode interactif se lance (tapez `exit` ou `quit` pour arrêter) :

```bash
python predict_text.py
```

Le script affiche le niveau, la méthode (règle ou CamemBERT), l'expression déclencheuse et l'avis du modèle sur chaque niveau.

## Contrat d'intégration

### `predict_urgency`

L'équipe chargée de la transcription importe directement les fonctions de `predict_text.py` :

```python
from predict_text import load_urgency_classifier, predict_urgency

tokenizer, model, device = load_urgency_classifier("./modele_sauvegarde")   # une seule fois
resultat = predict_urgency("Je ne me sens pas bien, j'ai des vertiges.", tokenizer, model, device)
```

Réponse :

```json
{
  "text": "Je ne me sens pas bien, j'ai des vertiges.",
  "urgency_level": 3,
  "score": 0.69,
  "method": "CamemBERT",
  "critical_phrase": null,
  "probabilities": [0.05, 0.12, 0.69, 0.08, 0.06]
}
```

| Champ | Contenu |
|---|---|
| `text` | Texte analysé |
| `urgency_level` | Niveau d'urgence, entier de 1 à 5 |
| `score` | Probabilité du niveau choisi par le modèle, ou `1.0` si la règle prioritaire a décidé |
| `method` | `"CamemBERT"` ou `"Règle prioritaire"` |
| `critical_phrase` | Expression critique détectée, ou `null` |
| `probabilities` | Avis du modèle sur les niveaux 1 à 5 (liste de 5 nombres), donné même quand la règle a décidé |

`score` est la probabilité donnée par le modèle, pas une probabilité calibrée de danger. Le vérificateur LLM prend cette sortie telle quelle.

### Erreurs

| Erreur | Cause |
|---|---|
| `RuntimeError: Modèle SAFE-AI introuvable dans '…'` | Le modèle n'est pas entraîné, ou le dossier indiqué est faux |
| `ValueError: Le texte d'entrée est vide.` | Phrase vide ou faite seulement d'espaces |

## Fonctionnement

### Les cinq niveaux

| Niveau | Signification | Exemple du dataset |
|---|---|---|
| 1 | Vie courante, aucun problème | « Je rentre tranquillement à la maison. » |
| 2 | Petit souci sans gravité : panne, retard, petit bobo | « Le robinet goutte et il faudrait le réparer. » |
| 3 | Situation inquiétante à surveiller, sans danger immédiat | « Je ne me sens pas très bien, j'ai des vertiges. » |
| 4 | Danger réel en cours, il faut agir vite | « Un homme tente de forcer la porte de mon appartement. » |
| 5 | Vie en danger immédiat | « Appelez les secours, cette personne ne respire plus. » |

### Analyse hybride

1. **Règle prioritaire (filet de sécurité).** Si le texte contient une expression critique explicite (« au secours », « à l'aide », « au feu », « au meurtre », « sauvez-moi », « laissez-moi »), le niveau 5 est donné immédiatement.
   - Le texte est d'abord normalisé : minuscules, sans accents, apostrophes typographiques (’) et traits d'union acceptés.
   - Les sens banals sont ignorés : « tourne au feu rouge », « cuit au feu de bois », « à l'aide d'un tournevis », « laissez-moi finir ma phrase ». C'est alors CamemBERT qui décide.
2. **Modèle CamemBERT fine-tuné.** Pour les autres phrases, le modèle prédit une classe de 0 à 4, convertie en niveau de 1 à 5, avec son score.

## Notes d'entraînement

- **Découpage :** stratifié par niveau, toujours le même (graine 42), après suppression des doublons. Les 139 phrases donnent 97 phrases d'entraînement, 21 de validation et 21 de test.
- **Complément :** `dataset_complement.csv` est ajouté **après le découpage**, à l'entraînement seulement. Les phrases de validation et de test ne changent donc jamais, et les comparaisons restent honnêtes. Une phrase du complément déjà présente dans le dataset est retirée.
- **Choix du meilleur modèle :** sur la validation (F1 macro), avec arrêt anticipé après 4 époques sans progrès.
- **Durée :** environ 20 à 30 minutes sur un portable sans carte graphique. Empêchez la mise en veille.
- **Nettoyage :** le dossier `resultats_entrainement/` (sauvegardes intermédiaires, environ 1 Go) peut être supprimé après l'entraînement.

## Résultats

Les mesures portent toujours sur les mêmes 21 phrases de validation et 21 phrases de test, mises de côté par `train.py`. Un niveau est « danger » à partir de 4.

| Modèle | Test : niveau exact | Test : danger correct | Validation : niveau exact | Validation : danger correct |
|---|---:|---:|---:|---:|
| Version d'origine | 10/21 (48 %) | 17/21 | 13/21 (62 %) | 15/21 |
| Nouveaux réglages d'entraînement | 12/21 (57 %) | 18/21 | 19/21 (90 %) | 20/21 |
| Réglages + 163 phrases | 13/21 (62 %) | 18/21 | 18/21 (86 %) | 21/21 |
| **Réglages + 341 phrases (version actuelle)** | **15/21 (71 %)** | 18/21 | 17/21 (81 %) | 20/21 |

- **Échantillon petit :** avec 21 phrases, une phrase vaut 5 points, donc ces écarts sont indicatifs.
- **Choix de la version :** il a été fait sur des phrases de réglage (la validation et des cas du vérificateur LLM : 32/49 contre 28/49), pas sur le test.
- **Avec le vérificateur LLM**, la décision danger / pas danger passe de 18/21 à 19/21 sur le test, sans danger manqué (voir [`../LLM_texte/README.md`](../LLM_texte/README.md)).

## Améliorations des 19 et 20 décembre 2026

Faites pour le projet commun, avec le vérificateur LLM. Les fichiers d'origine restent sur la branche `feature/safe-ai-improvements` du dépôt : pour revenir en arrière, il suffit de les y reprendre.

**Entraînement (`train.py`)**
- **Diagnostic :** le modèle d'origine s'arrêtait avant d'avoir vraiment appris. Il donnait environ 20 % à chacun des 5 niveaux, autant que le hasard (confiance moyenne 0,23).
- **Nouveaux réglages :** taux d'apprentissage 4e-5 au lieu de 2e-5 ; 20 époques au lieu de 8, avec un échauffement de 10 % ; patience 4 au lieu de 2.
- **Résultat :** la confiance moyenne passe à 0,57.
- **Nettoyage du code :** la lecture des CSV est commune aux deux fichiers, et la préparation des données a sa propre fonction (`prepare_splits`). Le découpage obtenu est identique à celui d'avant.

**Données (`dataset_complement.csv`)**
- 341 nouvelles phrases, environ 68 par niveau, dans le style du dataset, en deux lots : 163 phrases le 19/12, puis 178 le 20/12, centrées sur les frontières entre niveaux voisins, avec des paires de même sujet à des niveaux différents.
- Les phrases trop proches d'une phrase d'évaluation ont été retirées.
- L'ancien `dataset_urgence.csv` a été retiré : ses 39 phrases sont toutes dans `dataset_urgence_etendu.csv`, avec les mêmes étiquettes.

**Règle prioritaire (`predict_text.py`)**
- **Apostrophe typographique :** « à l’aide » (avec ’) et « sauvez moi » sans trait d'union sont maintenant reconnus.
- **Mots entiers :** « au feu » ne se déclenche plus dans « au feuilleton ».
- **Sens banals ignorés :** « au feu rouge », « au feu de bois », « à l'aide d'un tournevis », « laissez-moi réfléchir ».
- **Appels qui déclenchent toujours :** « Laissez-moi ! », « laissez-moi partir », « laissez-moi tranquille », « venez à l'aide de ma mère ».
- **Vérification :** sur les 139 phrases du dataset, la règle donne exactement le même résultat qu'avant.

**Sortie et dépendances**
- Nouveau champ `probabilities` dans la sortie de `predict_urgency` ; les autres champs ne changent pas.
- `requirements.txt` : `openai-whisper`, `sounddevice` et `scipy` retirés, car le module texte ne s'en sert pas ; `sentencepiece` et `protobuf` ajoutés, car le tokenizer de CamemBERT en a besoin.

## Dépannage

**`Modèle SAFE-AI introuvable dans './modele_sauvegarde'`**  
Lancez `python train.py`, depuis le dossier `camembert_ameliore`.

**`ModuleNotFoundError`**  
Activez l'environnement virtuel et installez les dépendances (voir [Installation](#installation)).

**L'installation de PyTorch échoue sous Windows**  
Le chemin est sans doute trop long : placez le projet ou l'environnement virtuel dans un dossier au chemin plus court.

**L'entraînement s'arrête ou dure des heures**  
L'ordinateur s'est sans doute mis en veille. Empêchez la mise en veille pendant l'entraînement.

## Points à relire

- **Les 341 phrases de `dataset_complement.csv` ont été écrites et annotées par un assistant IA (Claude).** Elles sont à relire par l'équipe.
- **Une contradiction dans le dataset :** « Aidez-moi un peu à porter ce carton s'il vous plaît » est au niveau 3, mais « Pourriez-vous m'aider à porter ce sac assez léger ? » au niveau 1.
- **Une faute de frappe probable :** « Il y a une bague bizarre qui traîne dans le couloir » (niveau 3) veut sans doute dire « un bagage bizarre ».
