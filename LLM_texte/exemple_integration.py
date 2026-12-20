"""Comment brancher l'arbitre derrière le module texte de l'équipe (predict_text.py).

À lancer depuis LLM_texte, avec le Python de l'environnement CamemBERT :
  python exemple_integration.py       (avec le Python de l'environnement CamemBERT)
"""
from arbitre import Arbitre
from pont_camembert import CamemBERT

camembert = CamemBERT()   # charge modele_sauvegarde, une seule fois au démarrage
arbitre = Arbitre()       # LLM local via Ollama

# Phrases successives renvoyées par Whisper (à remplacer par la vraie transcription)
conversation = [
    "On regarde un film d'horreur avec les enfants",
    "Attention, il est derrière toi avec un couteau !",
    "Mon chien s'appelle Danger, il est adorable",
]

historique = []
for phrase in conversation:
    resultat = camembert.analyser(phrase)                                # sortie de predict_urgency
    decision = arbitre.arbitrer_texte(phrase, resultat, historique[-3:])  # le LLM lit le contexte
    print(f"« {phrase} »")
    print(f"  CamemBERT : {resultat['urgency_level']}/5 ({resultat['method']})"
          f"  ->  arbitre : {decision['niveau']}/5 {decision['libelle']}  [{decision['source']}]")
    print(f"  {decision['justification']}")
    if decision["danger"]:
        print("  -> afficher une alerte dans l'interface (un humain décide)")
    historique.append(phrase)
