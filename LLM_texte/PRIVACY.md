# Confidentialité et données

## Fonctionnement actuel

Tout le traitement a lieu sur l'ordinateur :

- le module texte (règle des mots d'alerte + CamemBERT) tourne en local ;
- le LLM tourne dans Ollama, sur l'ordinateur ; le vérificateur ne lui parle qu'à l'adresse locale `http://localhost:11434`, sans passer par un proxy ;
- aucune phrase n'est envoyée à un service en ligne, et aucun service d'analyse d'audience ou de publicité n'est utilisé.

Le vérificateur n'enregistre pas les phrases qu'il reçoit. `src/lancer.py` affiche la décision dans le terminal sans la sauvegarder. Seul `src/evaluer.py` écrit dans `results/`, et seulement les phrases des fichiers de cas, qui sont des phrases d'exemple et pas des conversations réelles.

Internet ne sert qu'à installer Ollama et à télécharger le modèle, la première fois.

## Avant un usage avec de vraies personnes

Ce fonctionnement local ne remplace pas une étude de confidentialité. Avant tout usage réel :

- informer clairement les personnes et obtenir leur accord avant d'enregistrer leur voix ;
- expliquer ce qui est analysé, où, combien de temps c'est gardé et qui y a accès ;
- ne garder les phrases et les décisions que si c'est nécessaire, et les effacer selon un calendrier défini ;
- ne pas laisser Ollama en mode débogage, qui peut écrire les échanges dans ses journaux ;
- si le LLM tourne sur une autre machine que l'application, chiffrer les échanges et contrôler l'accès ;
- réaliser une analyse d'impact (AIPD) si le RGPD l'exige ;
- ne pas enregistrer de mineurs ou de personnes vulnérables sans accord et protection adaptés.

## Données sensibles

Les phrases analysées peuvent parler de santé, de violence, de lieux ou de personnes. Ce sont souvent des données sensibles. Il faut donc :

- traiter seulement la phrase en cours et les 3 précédentes, comme le fait le vérificateur ;
- ne pas croiser les phrases avec d'autres données personnelles ;
- ne pas utiliser la voix ou les phrases pour identifier une personne ;
- limiter l'accès aux décisions aux personnes chargées de relire les alertes.

## Sécurité

Le vérificateur vérifie le format de son entrée et limite le temps de réponse du LLM. Une mise en service réelle demanderait aussi :

- une authentification si le système est accessible par le réseau ;
- un journal des alertes et des décisions humaines, sans le texte des conversations ;
- le suivi des mises à jour de sécurité des dépendances et d'Ollama ;
- une procédure en cas d'incident ou de fuite de données.
