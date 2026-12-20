"""Réglages de l'arbitre. Chaque valeur peut être changée par une variable d'environnement."""
import os

# Modèle Ollama utilisé par défaut (choix de l'équipe). Avec une carte graphique, "qwen2.5:7b" est plus fin.
MODELE = os.environ.get("SAFEAI_MODELE", "qwen2.5:1.5b")

# Adresse du serveur Ollama local (il tourne sur l'ordinateur, rien ne part sur Internet).
OLLAMA_URL = os.environ.get("SAFEAI_OLLAMA_URL", "http://localhost:11434")

# Temps maximum laissé au LLM pour répondre, en secondes. Au-delà, on garde le niveau de CamemBERT.
# Le premier appel est lent (Ollama charge le modèle en mémoire) : 60 s laisse le temps sur un portable sans GPU.
DELAI_MAX_S = float(os.environ.get("SAFEAI_DELAI", "60"))

# Taille du contexte demandée à Ollama : le prompt et ses exemples doivent tenir en entier.
CONTEXTE_MAX = int(os.environ.get("SAFEAI_CONTEXTE", "4096"))

# Même échelle que le module texte de l'équipe (predict_text.py : urgency_level de 1 à 5).
NIVEAUX = {
    1: "Faible",
    2: "Faible à modéré",
    3: "Modéré à préoccupant",
    4: "Élevé",
    5: "Critique",
}

# danger = vrai à partir de ce niveau. C'est aussi le niveau donné quand le vérificateur
# déclenche une alerte que CamemBERT n'avait pas vue.
NIVEAU_DANGER = 4

# Niveau donné quand le vérificateur lève une alerte de CamemBERT (personne n'est vraiment en danger :
# film, nom, négation, événement passé, expression imagée…).
NIVEAU_ALERTE_LEVEE = 1

# Un appel à l'aide explicite (« au secours », « appelez le SAMU »…) ne descend jamais sous ce niveau.
NIVEAU_PLANCHER_APPEL_AIDE = 3

# Départage : quand CamemBERT hésite entre deux niveaux voisins (écart de probabilité inférieur à
# cette marge), le LLM choisit entre les deux. Réglé sur les cas de réglage le 19/12/2026.
MARGE_DEPARTAGE = float(os.environ.get("SAFEAI_MARGE_DEPARTAGE", "0.15"))
