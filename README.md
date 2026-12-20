# 🚨 SAFE-AI — Niveau d'urgence d'un message

À partir d'une phrase (transcrite depuis l'audio ou saisie), SAFE-AI estime un niveau d'urgence de **1** (vie courante) à **5** (vie en danger immédiat).

Le dépôt contient deux modules, qui s'enchaînent :

| Dossier | Rôle |
|---|---|
| [`camembert_ameliore/`](camembert_ameliore/) | **Module texte.** Une règle de mots d'alerte (« au secours », « à l'aide »…) et un modèle CamemBERT fine-tuné donnent un niveau de 1 à 5. |
| [`LLM_texte/`](LLM_texte/) | **Vérificateur LLM.** Un petit LLM local relit la phrase et confirme ou corrige la décision de CamemBERT, qui juge les mots mais pas le sens (« mon chien s'appelle Danger »). |

```text
phrase ──► camembert_ameliore (predict_text.py) ──► niveau 1 à 5 + avis du modèle
                                                        │
                                                        ▼
                                  LLM_texte (vérificateur) ──► niveau final + justification
```

## Démarrage rapide

1. **Module texte :** créez l'environnement Python et entraînez le modèle (`python train.py`). Le modèle entraîné n'est pas dans le dépôt, car il pèse 440 Mo. Voir [`camembert_ameliore/README.md`](camembert_ameliore/README.md).
2. **Vérificateur :** installez [Ollama](https://ollama.com), puis téléchargez le modèle avec `ollama pull qwen2.5:1.5b`. Voir [`LLM_texte/README.md`](LLM_texte/README.md).
3. **Essai de la chaîne complète,** depuis `LLM_texte/`, avec le Python de l'environnement du module texte :
   ```bash
   python lancer.py --texte "Mon chien s'appelle Danger"
   ```

Tout tourne en local, sans carte graphique : aucune phrase ne quitte l'ordinateur.

## Résultats

Mesurés une seule fois, le 20 décembre 2026, sur des phrases qui n'ont servi ni à l'entraînement ni aux réglages. Un niveau est « danger » à partir de 4.

| Version | Phrases de test du dataset (21) : niveau exact | Décision danger correcte | Cas pièges (30) : niveau exact | Décision danger correcte |
|---|---|---|---|---|
| Version d'origine (branche `feature/safe-ai-improvements`) | 10 | 17 | 11 | 18 |
| **CamemBERT amélioré + vérificateur LLM** | **15** | **19** | **16** | **24** |

Le détail de ces résultats, et ce qui reste à faire, est dans le README de chaque module.

## Limites

- **Données à relire :** les 341 phrases ajoutées à l'entraînement et les cas pièges ont été écrits par un assistant IA (Claude). L'équipe doit les relire.
- **Prototype pédagogique :** le système n'appelle jamais les secours automatiquement. Il donne un niveau, et un humain décide.
