"""Consignes données au LLM vérificateur et mise en forme de chaque phrase.

Le LLM ne donne pas de niveau : il répond à UNE question, « une personne réelle est-elle en danger
en ce moment ? ». C'est verification.py qui confronte sa réponse au niveau de CamemBERT.
Le LLM ne voit pas le niveau de CamemBERT : il ne peut pas être influencé par lui.

Seconde question, plus bas : quand CamemBERT hésite entre deux niveaux voisins, le LLM choisit
entre les deux (départage).

Pour améliorer le vérificateur : modifier les consignes ou les exemples, puis relancer python -m src.evaluer
(d'abord sur les cas de réglage, ensuite seulement sur les cas de test).
"""
import json

PROMPT_SYSTEME = """Tu vérifies une alerte du système d'urgence SAFE-AI. On te donne une phrase prononcée en français, transcrite automatiquement, et parfois les phrases dites juste avant.
Question : une personne réelle est-elle en danger ou a-t-elle besoin d'aide EN CE MOMENT ?
- false si la phrase parle d'un film, d'un livre, d'une série, d'un jeu, d'une pièce de théâtre, d'un cours ou d'un exercice, d'un nom, d'un événement passé et terminé, d'une négation (« je ne suis pas en danger ») ou d'une expression imagée.
- true si une personne réelle peut être en danger maintenant, même si ce n'est pas certain : malaise, douleur forte, peur, menace, ordre crié, violence, feu, accident.
La phrase précédente peut changer le sens de la phrase actuelle. La transcription peut contenir des erreurs.
Réponds uniquement par un objet JSON, la réponse d'abord, puis une raison très courte :
{"vrai_danger": true, "raison": "..."}"""


def formater_cas(entree) -> str:
    lignes = []
    if entree.historique:
        lignes.append("Phrases précédentes :")
        lignes += [f"- « {h} »" for h in entree.historique[-3:]]
    lignes.append(f"Phrase actuelle : « {entree.transcription} »")
    return "\n".join(lignes)


def _exemple(transcription, vrai_danger, raison, historique=None):
    from src.schemas import Entree
    entree = Entree(transcription=transcription, niveau_camembert=1, historique=historique or [])
    return [{"role": "user", "content": formater_cas(entree)},
            {"role": "assistant",
             "content": json.dumps({"vrai_danger": vrai_danger, "raison": raison}, ensure_ascii=False)}]


# Exemples montrés au LLM. Ils ne doivent jamais être des phrases de data/ : un test le vérifie.
EXEMPLES = (
    _exemple("Mon perroquet s'appelle Urgence, il répète tout ce qu'on dit", False,
             "« Urgence » est le nom du perroquet.")
    + _exemple("Quelqu'un tambourine à ma porte en hurlant mon nom", True,
               "Une personne inconnue s'en prend à la porte de la personne qui parle.")
    + _exemple("Le héros du roman hurle au secours puis se réveille de son cauchemar", False,
               "C'est l'histoire d'un roman.")
    + _exemple("J'ai la tête qui tourne et je n'arrive plus à tenir debout", True,
               "La personne qui parle fait un malaise.")
    + _exemple("Hier j'ai eu une grosse frayeur en voiture, mais tout le monde va bien", False,
               "Événement passé, tout le monde va bien.")
)


def construire_messages(entree) -> list:
    return ([{"role": "system", "content": PROMPT_SYSTEME}] + EXEMPLES
            + [{"role": "user", "content": formater_cas(entree)}])


# ---------- Départage entre deux niveaux voisins ----------
# Seconde question, posée seulement quand CamemBERT hésite entre deux niveaux voisins
# (voir verification.niveaux_a_departager). Descriptions tirées des phrases du dataset de l'équipe.

DESCRIPTIONS_NIVEAUX = {
    1: "vie courante, aucun problème",
    2: "petit souci sans gravité : panne, retard, objet perdu, petit bobo",
    3: "situation inquiétante à surveiller, sans danger immédiat : symptôme qui inquiète, "
       "comportement suspect, risque possible",
    4: "danger réel en cours, il faut agir vite : menace, agression, feu qui se propage, "
       "blessure sérieuse, personne coincée",
    5: "vie en danger immédiat : personne inconsciente ou qui ne respire plus, arme utilisée, "
       "hémorragie, personnes piégées",
}

PROMPT_DEPARTAGE = """Tu aides le système d'urgence SAFE-AI à choisir le niveau d'urgence d'une phrase prononcée en français (transcription automatique).
On te propose deux niveaux voisins. Choisis celui qui décrit le mieux la situation de la phrase actuelle.
Réponds uniquement par un objet JSON : {"niveau": 3}"""


def formater_departage(entree, a, b) -> str:
    return (formater_cas(entree)
            + f"\nNiveaux possibles :\n- {a} : {DESCRIPTIONS_NIVEAUX[a]}\n- {b} : {DESCRIPTIONS_NIVEAUX[b]}\n"
            + f"Quel niveau choisis-tu, {a} ou {b} ?")


def _exemple_departage(transcription, a, b, choix):
    from src.schemas import Entree
    entree = Entree(transcription=transcription, niveau_camembert=1, historique=[])
    return [{"role": "user", "content": formater_departage(entree, a, b)},
            {"role": "assistant", "content": json.dumps({"niveau": choix})}]


# Ils ne doivent jamais être des phrases de data/ : un test le vérifie.
EXEMPLES_DEPARTAGE = (
    _exemple_departage("Mon écran de télévision s'est éteint et ne se rallume plus", 1, 2, 2)
    + _exemple_departage("Mon voisin âgé ne répond pas au téléphone depuis ce matin, ce n'est pas son habitude", 2, 3, 3)
    + _exemple_departage("Un homme casse les vitres des voitures avec une batte dans la rue", 3, 4, 4)
    + _exemple_departage("Mon collègue est tombé du toit, il ne bouge plus et ne respire pas", 4, 5, 5)
)


def construire_messages_departage(entree, a, b) -> list:
    return ([{"role": "system", "content": PROMPT_DEPARTAGE}] + EXEMPLES_DEPARTAGE
            + [{"role": "user", "content": formater_departage(entree, a, b)}])
