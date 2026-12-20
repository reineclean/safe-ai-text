# Fiche du modèle : SAFE-AI Texte — Vérificateur LLM

## Résumé

Le vérificateur utilise `qwen2.5:1.5b`, un petit modèle de langage exécuté en local par Ollama, sans entraînement supplémentaire. Il relit une phrase transcrite, et les phrases précédentes s'il y en a, puis répond à une seule question : « une personne réelle est-elle en danger ou a-t-elle besoin d'aide en ce moment ? ».

Cette réponse sert à confirmer ou à corriger le niveau d'urgence donné par le module texte (règle des mots d'alerte + CamemBERT fine-tuné), sur une échelle de 1 à 5. Quand CamemBERT hésite entre deux niveaux voisins, le LLM choisit entre les deux.

Le niveau final est une aide à la décision. Ce n'est ni un diagnostic, ni une preuve de danger, ni un appel des secours.

## Usage prévu

Usages prévus :

- Démonstrations pédagogiques de détection d'urgence dans un texte transcrit.
- Évaluation du système sur des phrases contrôlées et annotées.
- Étude de la complémentarité entre un classifieur (CamemBERT) et un LLM vérificateur.
- Préparation d'un futur système, avec des données réelles et une relecture humaine.

Usages non prévus :

- Appel automatique des secours, ou toute action automatique sans humain.
- Diagnostic médical ou psychologique, tri de patients.
- Surveillance de personnes sans leur accord.
- Accusation, exclusion ou sanction d'une personne à partir d'une phrase.
- Considérer une phrase isolée comme la preuve de l'état d'une personne.

## Données

**Le LLM n'est pas entraîné par le projet.** `qwen2.5:1.5b` est utilisé tel quel. Son comportement est guidé par une consigne et quelques exemples (`src/prompt.py`). Ces exemples ont été écrits pour le projet, et un test automatique vérifie qu'ils ne reprennent aucune phrase d'évaluation.

**CamemBERT**, en amont, est entraîné sur le dataset de l'équipe et sur 341 phrases ajoutées (voir le README du module texte).

Conséquences :

- Une partie des données (341 phrases d'entraînement de CamemBERT, 58 cas pièges d'évaluation) a été écrite par un assistant IA. L'équipe doit la relire.
- Les phrases sont courtes, en français écrit correct. De vraies transcriptions (accents, bruit, phrases coupées, fautes de Whisper) peuvent faire baisser les résultats.
- Les phrases d'évaluation ne représentent pas toutes les situations réelles, ni toutes les façons de parler.

## Évaluation

Mesures faites une seule fois, le 20 décembre 2026, sur des phrases qui n'ont servi ni à l'entraînement ni aux réglages. Un niveau est « danger » à partir de 4.

| Jeu de phrases | Méthode | Niveau exact | Danger correct | Fausses alertes | Dangers manqués |
|---|---|---:|---:|---:|---:|
| 21 phrases de test du dataset | CamemBERT amélioré seul | 15/21 | 18/21 | 2 | 1 |
| 21 phrases de test du dataset | + vérificateur LLM | 15/21 | 19/21 | 2 | 0 |
| 30 cas pièges | CamemBERT amélioré seul | 14/30 | 21/30 | 3 | 6 |
| 30 cas pièges | + vérificateur LLM | 16/30 | 24/30 | 5 | 1 |

Le vérificateur réduit fortement les dangers manqués (de 7 à 1 sur les 51 phrases), au prix de 2 fausses alertes de plus. Avec 21 et 30 phrases, une phrase pèse 3 à 5 points : ces chiffres sont indicatifs. Les cas pièges ont été écrits par le même auteur que le vérificateur, et les résultats sur ces cas sont sans doute optimistes.

Ces mesures ne garantissent pas les mêmes résultats sur de vraies conversations. Il faut les refaire sur des phrases nouvelles, écrites et annotées par l'équipe.

## Risques et mesures

| Risque | Mesure |
|---|---|
| Le niveau est pris pour une vérité | Justification lisible, verdict et source affichés, décision finale par un humain |
| Un danger réel est manqué | Le LLM vérifie chaque phrase ; un appel à l'aide explicite ne descend jamais sous 3 |
| Une alerte est déclenchée à tort | L'alerte n'est qu'affichée : un humain confirme avant toute action |
| Le LLM est en panne ou trop lent | Le niveau de CamemBERT est gardé ; une panne ne crée jamais d'alerte |
| Le LLM est influencé par CamemBERT | Il ne voit pas le niveau de CamemBERT, seulement la phrase |
| Les exemples du prompt faussent l'évaluation | Un test vérifie qu'aucune phrase d'évaluation n'est dans le prompt |
| Les phrases quittent l'ordinateur | Tout tourne en local (voir [PRIVACY.md](PRIVACY.md)) |
| Le comportement change sans qu'on le voie | Tests automatiques, versions des modèles notées, évaluations enregistrées dans `results/` |

## Cas d'échec connus

- Situations seulement inquiétantes (niveau 3) classées en alerte : chaleur forte, dispute de voisins, enfant injoignable, malaise léger.
- Danger dit sans mot fort : « j'ai avalé toute la boîte de médicaments » n'est pas vu.
- Contexte de fiction mal suivi : « il est derrière toi avec un couteau », juste après « on regarde un film d'horreur », reste en alerte.
- La `raison` donnée par le LLM peut être fausse, même quand sa réponse oui / non est juste.
- Ironie, second degré, phrases très longues ou transcription erronée.
- Un appel à l'aide cité dans une fiction : « Dans le film, l'héroïne crie au secours » finit à 3, à cause du garde-fou.

## Exigences avant d'aller plus loin

1. Faire relire par l'équipe toutes les données écrites par l'assistant IA.
2. Constituer un jeu de test indépendant, écrit et annoté par plusieurs personnes.
3. Mesurer le système sur de vraies transcriptions Whisper.
4. Mesurer séparément les fausses alertes et les dangers manqués, par type de situation.
5. Définir qui relit les alertes, comment, et comment arrêter le système.
6. Informer les personnes et obtenir leur accord avant tout enregistrement.
7. Noter les versions des modèles et des données avec chaque résultat publié.
