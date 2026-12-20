"""Le cœur du module : reçoit la phrase et le résultat de CamemBERT, et rend le niveau d'urgence final.

Le LLM est un VÉRIFICATEUR, pas un juge :
1. il lit la phrase (et les précédentes) et répond à une question : « quelqu'un est-il vraiment
   en danger en ce moment ? » (prompt.py) ;
2. verification.py compare sa réponse à la décision d'alerte de CamemBERT (niveau >= 4) ;
3. même avis : le niveau de CamemBERT est confirmé ; avis contraire : l'alerte est levée ou déclenchée ;
4. si CamemBERT, confirmé, hésitait entre deux niveaux voisins, le LLM choisit entre les deux
   (seconde question, voir verification.niveaux_a_departager).
"""
import time

from src import config
from src.llm_client import ErreurLLM, interroger_ollama
from src.prompt import construire_messages, construire_messages_departage
from src.regles import appliquer_garde_fous, decision_secours
from src.schemas import extraire_json, normaliser_entree, valider_choix, valider_reponse
from src.verification import niveaux_a_departager, verifier


class Arbitre:
    """
    arbitre = Arbitre()
    decision = arbitre.arbitrer_texte(transcription, resultat_de_predict_urgency)

    client : fonction(messages) -> texte. Par défaut, Ollama. Les tests en passent une fausse.
    utiliser_llm=False : niveau de CamemBERT + garde-fou seulement (point de comparaison, ou sans Ollama).
    """

    def __init__(self, modele=None, url=None, delai=None, client=None, utiliser_llm=True):
        self.modele = modele or config.MODELE
        url = url or config.OLLAMA_URL
        delai = delai or config.DELAI_MAX_S
        self.utiliser_llm = utiliser_llm
        self.client = client or (lambda messages: interroger_ollama(messages, self.modele, url, delai))

    def arbitrer_texte(self, transcription: str, resultat_camembert: dict, historique=None) -> dict:
        """Raccourci : la phrase, la sortie de predict_urgency et, si besoin, les phrases précédentes."""
        return self.arbitrer({"transcription": transcription, "camembert": resultat_camembert,
                              "historique": historique or []})

    def interroger(self, entree):
        """Réponse du LLM à la question de vérification ({"vrai_danger", "raison"}), ou ErreurLLM."""
        brut = self.client(construire_messages(entree))
        reponse = valider_reponse(extraire_json(brut))
        if reponse is None:
            raise ErreurLLM(f"Réponse du LLM inutilisable : {str(brut)[:200]}")
        return reponse

    def departager(self, entree, niveaux):
        """Niveau choisi par le LLM parmi les deux proposés, ou None s'il répond de travers ou pas du tout."""
        try:
            brut = self.client(construire_messages_departage(entree, *niveaux))
        except ErreurLLM:
            return None
        return valider_choix(extraire_json(brut), niveaux)

    def arbitrer(self, donnees: dict) -> dict:
        entree = normaliser_entree(donnees)
        debut = time.perf_counter()
        n = entree.niveau_camembert
        avertissement = None
        reponse = None
        departage = None
        # 1. Le LLM lit la phrase (et les précédentes) : quelqu'un est-il vraiment en danger ?
        if self.utiliser_llm:
            try:
                reponse = self.interroger(entree)
            except ErreurLLM as e:
                avertissement = str(e)
        # 2. Sa réponse confirme ou corrige la décision d'alerte de CamemBERT
        if reponse is not None:
            v = verifier(n, reponse["vrai_danger"])
            niveau, verdict = v["niveau"], v["verdict"]
            # 2 bis. CamemBERT hésitait entre deux niveaux voisins : le LLM choisit entre les deux
            niveaux = niveaux_a_departager(entree, v)
            precision = ""
            if niveaux:
                choix = self.departager(entree, niveaux)
                departage = {"entre": list(niveaux), "choix": choix}
                if choix is not None:
                    precision = f" ; entre {niveaux[0]} et {niveaux[1]}, le LLM a choisi {choix}"
                    if choix != niveau:
                        niveau, verdict = choix, "corrigé"
            lecture = f" Lecture du LLM : {reponse['raison']}" if reponse["raison"] else ""
            if niveau == n:
                justification = f"Niveau {n} de CamemBERT confirmé ({v['raison']}{precision}).{lecture}"
            else:
                justification = f"CamemBERT disait {n}, corrigé en {niveau} ({v['raison']}{precision}).{lecture}"
            sortie = {"niveau": niveau, "verdict": verdict, "justification": justification, "source": "llm"}
        # 3. Secours : le LLM ne répond pas -> on garde le niveau de CamemBERT
        else:
            sortie = decision_secours(entree)
            sortie.update({"verdict": "non vérifié", "source": "camembert"})
        # 4. Garde-fou sur toute décision : un appel à l'aide explicite n'est jamais classé trop bas
        sortie = appliquer_garde_fous(sortie, entree)

        niveau = sortie["niveau"]
        resultat = {
            "niveau": niveau,
            "libelle": config.NIVEAUX[niveau],
            "danger": niveau >= config.NIVEAU_DANGER,
            "niveau_camembert": n,
            "correction": niveau - n,  # > 0 : relevé, < 0 : abaissé, 0 : confirmé
            "verdict": sortie["verdict"],  # confirmé / corrigé / non vérifié
            "justification": sortie["justification"],
            "verification": reponse,  # {"vrai_danger", "raison"} du LLM, ou None
            "departage": departage,  # {"entre": [a, b], "choix": n ou None}, ou None si pas de départage
            "source": sortie["source"],
            "duree_s": round(time.perf_counter() - debut, 2),
        }
        if avertissement:
            resultat["avertissement"] = avertissement
        return resultat
