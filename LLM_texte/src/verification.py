"""Le LLM vérifie, il ne juge plus : il confirme ou corrige la DÉCISION D'ALERTE de CamemBERT.

Le LLM répond à une seule question (voir prompt.py) :
  « Une personne réelle est-elle en danger ou a-t-elle besoin d'aide en ce moment ? »  -> vrai_danger

On compare avec CamemBERT (alerte = niveau >= NIVEAU_DANGER) :
  - même avis                                   -> niveau de CamemBERT CONFIRMÉ, on n'y touche pas ;
  - CamemBERT alerte, le LLM ne voit pas de danger (film, nom, négation, passé, expression…)
                                                -> alerte levée : NIVEAU_ALERTE_LEVEE ;
  - CamemBERT n'alerte pas, le LLM voit un danger réel décrit avec des mots ordinaires
                                                -> alerte déclenchée : NIVEAU_DANGER.

Pourquoi une seule question : un petit LLM (1,5 milliard de paramètres) note mal sur 5 niveaux
et se contredit sur plusieurs questions à la fois, mais répond bien à une question simple
(essais du 19/12/2026, voir README).

Départage (niveaux_a_departager) : le LLM ne choisit jamais parmi 5 niveaux, mais il sait choisir
entre DEUX niveaux voisins. On le lui demande seulement quand CamemBERT est confirmé mais hésitant :
ses deux niveaux les plus probables sont voisins, du même côté du seuil d'alerte, et à moins de
MARGE_DEPARTAGE l'un de l'autre.
Quand le vérificateur corrige CamemBERT, pas de départage (essais du 20/12/2026 sur les cas de réglage) :
  - alerte levée : le niveau reste NIVEAU_ALERTE_LEVEE (proposer 2 ou 3 faisait moins bien) ;
  - alerte déclenchée : le niveau reste NIVEAU_DANGER (le LLM choisissait 5 trop souvent).
"""
from src.config import MARGE_DEPARTAGE, NIVEAU_ALERTE_LEVEE, NIVEAU_DANGER


def verifier(niveau_camembert: int, vrai_danger: bool) -> dict:
    """Confronte le niveau de CamemBERT à la réponse du LLM."""
    alerte = niveau_camembert >= NIVEAU_DANGER
    if alerte == vrai_danger:
        raison = "danger réel confirmé" if alerte else "pas de danger réel, comme l'indique CamemBERT"
        return {"niveau": niveau_camembert, "verdict": "confirmé", "raison": raison}
    if alerte:
        return {"niveau": NIVEAU_ALERTE_LEVEE, "verdict": "corrigé",
                "raison": "personne n'est vraiment en danger en ce moment : alerte levée"}
    return {"niveau": NIVEAU_DANGER, "verdict": "corrigé",
            "raison": "danger réel que CamemBERT n'a pas reconnu : alerte déclenchée"}


def niveaux_a_departager(entree, verification: dict):
    """Les deux niveaux voisins entre lesquels le LLM doit choisir, ou None s'il n'y a rien à départager."""
    if verification["verdict"] == "corrigé":
        return None  # alerte levée ou déclenchée : niveau fixe (voir plus haut)
    p = entree.probabilites
    if not p or entree.regle_prioritaire():
        return None  # pas d'avis de CamemBERT, ou niveau imposé par une expression d'alerte
    premier, second = sorted(range(1, 6), key=lambda n: -p[n - 1])[:2]
    if premier != verification["niveau"] or abs(premier - second) != 1:
        return None
    if (premier >= NIVEAU_DANGER) != (second >= NIVEAU_DANGER):
        return None  # la question d'alerte est déjà tranchée par le vérificateur
    if p[premier - 1] - p[second - 1] >= MARGE_DEPARTAGE:
        return None  # CamemBERT est assez sûr de lui
    return (min(premier, second), max(premier, second))
