# Vérificateur LLM : justification des choix

## But et portée

Ce document explique pourquoi le vérificateur fonctionne ainsi : la question posée au LLM, les niveaux donnés après une correction, le garde-fou, le départage et le choix du modèle. Chaque choix a été comparé à d'autres sur les **phrases de réglage** (49 phrases : `data/cas_reglage.jsonl` et `data/cas_camarade_validation.jsonl`). Les phrases de test n'ont servi qu'une fois, à la fin, pour la mesure.

## Pourquoi un vérificateur, et pas un juge

Quatre façons de faire ont été essayées, dans l'ordre :

| Essai | Principe | Résultat |
|---|---|---|
| 1. LLM juge (18/12) | Le LLM redonne un niveau de 1 à 5 | Il se contredit et abîme les bons résultats de CamemBERT : 5/21 au lieu de 10/21 sur les phrases de test du dataset |
| 2. Quatre questions oui / non | Irréel ? problème ? danger ? vie en danger ? | Les réponses se contredisent d'une question à l'autre |
| 3. Une seule question (19/12) | « Une personne réelle est-elle en danger en ce moment ? » | Sur les phrases de réglage : « oui » aux 17 vrais dangers, « non » à toutes les phrases de fiction, de noms et de vie courante |
| 4. Question + départage (20/12) | Une seule question, puis un choix entre deux niveaux voisins si CamemBERT hésite | Niveau exact sur les 49 phrases de réglage : 43 au lieu de 42 |

Un petit modèle (1,5 milliard de paramètres) répond bien à une question simple sur le sens d'une phrase, mais il place mal une phrase sur une échelle de 5 niveaux. CamemBERT, entraîné sur l'échelle de l'équipe, fait l'inverse. Le vérificateur garde donc le niveau de CamemBERT et demande au LLM seulement ce qu'il sait faire : comprendre si le danger est réel.

## Pourquoi le LLM ne voit pas le niveau de CamemBERT

Quand un petit modèle voit une réponse déjà donnée, il a tendance à l'approuver. Le LLM reçoit donc seulement la phrase et les phrases précédentes. Un test automatique vérifie que le message envoyé au LLM ne contient ni le niveau, ni le score de CamemBERT.

## Niveaux donnés après une correction

| Situation | Niveau donné | Raison |
|---|---|---|
| CamemBERT alerte, le LLM dit « pas de danger » | 1 | Les alertes levées sont des films, des noms, des négations, des événements passés ou des expressions imagées : personne n'est en danger |
| CamemBERT n'alerte pas, le LLM dit « danger » | 4 | C'est le premier niveau d'alerte. Le LLM sait qu'il y a un danger, pas à quel point il est grave : un humain regarde |

Ces valeurs sont réglées dans `src/config.py` (`NIVEAU_ALERTE_LEVEE`, `NIVEAU_DANGER`).

## Garde-fou sur les appels à l'aide

Une phrase qui contient un appel à l'aide explicite (« au secours », « à l'aide ! », « aidez-moi », « au feu ! », « appelez le SAMU »…) ne descend jamais sous le niveau 3, même si le LLM dit qu'il n'y a pas de danger. Le garde-fou peut seulement relever un niveau.

Ce choix est assumé : « Dans le film, l'héroïne crie au secours » finit à 3 au lieu de 1. Une phrase à surveiller à tort coûte moins cher qu'une détresse manquée. Le niveau 3 signale la phrase sans déclencher d'alerte.

Les expressions banales sont ignorées : « au feu rouge », « feu d'artifice », « à l'aide d'un tournevis », « aidez-moi à porter ce carton », « je meurs de faim ». Des tests le vérifient.

## Départage entre deux niveaux voisins

Choisir entre **deux** niveaux est bien plus facile pour le LLM que choisir parmi cinq. Le départage n'a lieu que si toutes ces conditions sont remplies :

- le LLM a confirmé la décision de CamemBERT ;
- les deux niveaux les plus probables pour CamemBERT sont voisins (2 et 3, par exemple) ;
- ils sont du même côté du seuil d'alerte (pas 3 et 4 : c'est la vérification qui tranche) ;
- leur écart de probabilité est inférieur à 0,15 (`MARGE_DEPARTAGE`) ;
- la règle des mots d'alerte n'a pas décidé seule.

Le LLM reçoit une courte description de chaque niveau, tirée du dataset de l'équipe, et des exemples qui ne reprennent aucune phrase d'évaluation.

| Essai sur les 49 phrases de réglage | Niveau exact |
|---|---:|
| CamemBERT actuel + vérification, sans départage | 42 |
| + départage, seulement quand le niveau est confirmé (choix actuel) | **43** |
| + départage partout, même après une correction | 41 |
| CamemBERT précédent + vérification, sans départage | 37 |
| CamemBERT précédent + vérification + départage | 41 |

Après une alerte levée ou déclenchée, le LLM choisissait trop souvent 5 au lieu de 4 : le départage n'est donc pas fait dans ces cas-là.

## Choix du modèle

| Modèle | Validation du dataset (21 phrases) | Gain du départage | Temps |
|---|---:|---:|---|
| `qwen2.5:1.5b` (choix actuel) | 17/21 | +2 | environ 4 s par phrase |
| `qwen2.5:3b`, même prompt | 14/21 | +1 | environ 50 % plus lent |
| `qwen2.5:3b`, prompt adapté | égal au 1,5b | — | environ 50 % plus lent |

Avec le même prompt, le 3b voit du danger partout : « le portail électrique ne s'ouvre plus » passe en alerte. Sur un portable de 8 Go de mémoire sans carte graphique, le 1,5b reste le meilleur compromis. Un modèle de 7 milliards de paramètres demanderait une carte graphique ou 16 Go de mémoire.

## Autres réglages

- **Température 0 et réponse en JSON** : la même phrase donne en principe la même réponse, et la réponse se lit sans ambiguïté.
- **Les 3 phrases précédentes** sont transmises : assez pour comprendre un contexte (« on regarde un film d'horreur »), sans allonger le prompt.
- **Délai de 60 s** : le premier appel est lent, le temps qu'Ollama charge le modèle ; au-delà, le niveau de CamemBERT est gardé.
- **Ollama en local** : aucune phrase ne quitte l'ordinateur (voir [PRIVACY.md](PRIVACY.md)).

## Limites de ces justifications

- Les essais ont été faits sur 49 phrases de réglage : un écart d'une ou deux phrases peut venir du hasard.
- Une partie des phrases de réglage a été écrite par l'assistant IA qui a conçu le vérificateur.
- Les choix devront être revus avec de nouvelles phrases, écrites et annotées par l'équipe.
