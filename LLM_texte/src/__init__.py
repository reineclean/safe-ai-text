"""SAFE-AI — vérificateur LLM : relit la phrase transcrite pour confirmer ou corriger le niveau d'urgence de CamemBERT.

Les modules du vérificateur (arbitre, config, llm_client, prompt, regles, schemas, verification) n'utilisent que
la bibliothèque standard. pont_camembert, sorties_camembert et analyse_camembert ont besoin de l'environnement CamemBERT.
"""
from src.arbitre import Arbitre
from src.schemas import normaliser_entree

__all__ = ["Arbitre", "normaliser_entree"]
