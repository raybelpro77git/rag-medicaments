# RAG médicaments

Un système de questions-réponses pour les professionnels de santé, fondé sur les RCP (résumés des caractéristiques du produit), les documents officiels des médicaments en France.

Il cherche les passages utiles, rédige une réponse courte à partir d'eux, et renvoie ces passages pour que chaque réponse puisse être vérifiée.

> **Version 1.** Le système fonctionne de bout en bout et ses résultats sont mesurés. Il va encore évoluer : les améliorations déjà prévues sont dans [Prochaines versions](#prochaines-versions), et chacune sera comparée aux résultats de cette V1.

> **Projet d'apprentissage et de démonstration.** Ce n'est pas un dispositif médical. Aucun professionnel de santé n'a validé les réponses, et certaines sont fausses (voir [Résultats de la V1](#résultats-de-la-v1)).

## Exemple

**Question :** Combien de comprimés de Spifen 400 peut-on prendre au maximum sur 24 heures ?

**Réponse :** [1] Le passage indique que le maximum autorisé est de **3 comprimés de 400 mg par jour**, soit **1200 mg**.

**Passage [1], trouvé par la recherche et donné au modèle :**

> *IBUPROFÈNE – SPIFEN 400 mg, comprimé pelliculé > 4.2 Posologie et mode d'administration > Posologie > Affections douloureuses et/ou états fébriles*
>
> 1 comprimé pelliculé à 400 mg par prise, à renouveler si nécessaire, **sans dépasser 3 comprimés à 400 mg par jour (soit 1200 mg par jour)**.
>
> Source : [RCP du Spifen 400 mg](https://annexes.cellar-c2.services.clever-cloud.com/rcp/27/66281427.html)

Le numéro [1] dans la réponse renvoie à ce passage : on peut donc vérifier la dose dans le document officiel.

Sans les passages, le même modèle prenait le Spifen (ibuprofène) pour du paracétamol et répondait 4000 mg.

## Fonctionnement

```mermaid
flowchart LR
    A[Fichiers officiels] --> B[Extraction des sections]
    B --> C[Découpage<br/>2 775 passages]
    C --> D[Embeddings<br/>harrier 0.6b]
    D --> E[(Qdrant)]
    Q[Question] --> V[Embedding<br/>harrier 0.6b<br/>+ consigne de recherche]
    V --> F[Recherche sémantique<br/>5 passages]
    E --> F
    F --> G[Prompt<br/>consigne du LLM + passages + question]
    G --> H[Ministral 3 3B<br/>Ollama]
    H --> R[Réponse + passages]
```

- **Périmètre :** 100 médicaments parmi les plus délivrés, un par molécule, et 5 sections de leur RCP : posologie, contre-indications, interactions, grossesse et allaitement, effets indésirables.
- **Découpage :** il suit les titres des documents. Chaque passage garde le nom du médicament et les titres de sa section.
- **Consigne de recherche :** harrier reçoit la question avec une consigne courte, qui lui demande de trouver les passages qui y répondent. Les passages, eux, sont transformés sans consigne, comme le modèle a été entraîné.
- **Consigne du LLM :** répondre seulement à partir des passages, vérifier le nom du médicament, et dire quand l'information manque.

## Outils

| Rôle | Outil |
|---|---|
| Embeddings | [harrier-oss-v1-0.6b](https://huggingface.co/microsoft/harrier-oss-v1-0.6b), sentence-transformers, PyTorch |
| Base vectorielle | Qdrant (mode local, similarité cosinus) |
| LLM | [Ministral 3 3B Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512), quantifié (Q4_K_M), Ollama |
| Préparation des données | pandas, Beautiful Soup |
| Qualité du code | pytest (119 tests), Ruff, uv |

Tout tourne en local, sur une carte graphique de 8 Go.

## Résultats de la V1

Mesurés sur un jeu d'évaluation écrit pour le projet : 40 questions dont la réponse est connue, et 10 questions pièges dont la réponse n'est pas dans les documents. Les questions ont été écrites avant de lancer la recherche.

| Question posée | Mesure | Résultat |
|---|---|---|
| Le bon passage est-il trouvé ? | Recall@5 | **90 %** |
| Est-il bien placé ? | MRR | **0,78** |
| La réponse est-elle juste ? | Réponses justes | **80 %** (32 sur 40) |
| Est-elle fausse ? | Réponses fausses | **10 %** (4 sur 40) |
| Sait-il dire qu'il ne sait pas ? | Pièges bien refusés | **9 sur 10** |

Les 4 autres réponses sont incomplètes, ou disent que l'information manque. Les réponses ont été comparées aux passages par une approche mixte : jugement humain et *LLM-as-a-judge*.

**D'où viennent les erreurs ?**

| | Réponse juste | Pas juste |
|---|---|---|
| Bon passage trouvé | 31 | 5 (erreurs du LLM) |
| Bon passage absent | 1 | 3 (erreurs de la recherche) |

Le LLM se trompe surtout en lisant les seuils. Par exemple, pour une clairance de la créatinine de 5 mL/min, il a utilisé la ligne « 10-50 mL/min » au lieu de « <10 mL/min ».

**Limites :** le jeu d'évaluation est petit : avec 40 questions, une seule réponse différente change le résultat de 2,5 points. Un petit écart entre deux versions peut donc être dû au hasard. De plus, les questions n'ont pas été écrites par un professionnel de santé.

## Installation

Il faut Python 3.12, [uv](https://docs.astral.sh/uv/) et [Ollama](https://ollama.com/). Sous Windows et Linux, uv installe la version CUDA de PyTorch.

```bash
git clone https://github.com/raybelpro77git/rag-medicaments.git
cd rag-medicaments
uv sync
ollama pull ministral-3:3b
```

Les documents des médicaments ne sont pas dans ce dépôt. Il faut placer ces fichiers dans `data/raw/` :

| Fichier | Contenu |
|---|---|
| `CIS_bdpm.txt`, `CIS_CIP_bdpm.txt`, `CIS_COMPO_bdpm.txt` | médicaments, boîtes et compositions (base de données publique des médicaments) |
| `NB_2025_cip13.CSV.gz` | nombre de boîtes délivrées (Open Medic) |
| `rcps-20261208t103550z-aeae274b3758.csv.gz` | export des RCP |

Puis construire l'index, dans cet ordre :

```bash
uv run python -m rag_medicaments.medicaments.preparer_medicaments
uv run python -m rag_medicaments.rcp.preparer_sections
uv run python -m rag_medicaments.passages.preparer_passages
uv run python -m rag_medicaments.vecteurs.preparer_vecteurs
uv run python -m rag_medicaments.vecteurs.preparer_index
```

## Utilisation

Poser une question, avec Ollama lancé :

```bash
uv run python -m rag_medicaments.poser_question "Combien de comprimés de Spifen 400 peut-on prendre au maximum sur 24 heures ?"
```

La réponse s'affiche, suivie des 5 passages donnés au LLM et du lien vers chaque RCP.

Lancer les évaluations et les tests :

```bash
uv run python -m rag_medicaments.evaluation.evaluer_recherche
uv run python -m rag_medicaments.evaluation.collecter_reponses
uv run pytest
```

## Organisation du projet

```
src/rag_medicaments/
├── medicaments/   choix des 100 médicaments
├── rcp/           extraction et nettoyage des documents
├── passages/      découpage
├── vecteurs/      embeddings et index Qdrant
├── recherche/     recherche sémantique
├── generation/    prompt et appel au LLM
├── evaluation/    mesures et collecte des réponses
├── rag.py         le système complet
└── poser_question.py   la commande pour poser une question
data/evaluation/   questions, réponses et verdicts
tests/             même organisation que src/
```

## Prochaines versions

**V1, terminée :**

- [x] Recherche sémantique, évaluée
- [x] Réponses rédigées par un LLM local, évaluées

**Améliorations prévues :**

- [ ] Meilleure consigne et meilleure présentation des tableaux, pour réduire les erreurs de lecture du LLM
- [ ] Reranker et recherche hybride, pour trouver plus souvent le bon passage
- [ ] Fine-tuning avec LoRA
- [ ] Démo en ligne : API et interface React

## Données

Les documents viennent de sources publiques françaises : la base de données publique des médicaments, Open Medic et l'ANSM. Leur texte n'est pas redistribué ici, à part de courts extraits cités en exemple ou dans le jeu d'évaluation.
