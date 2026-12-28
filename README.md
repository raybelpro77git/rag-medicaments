# RAG médicaments

Un système de questions-réponses pour les professionnels de santé, fondé sur les RCP (résumés des caractéristiques du produit), les documents officiels des médicaments en France.

Il cherche les passages utiles, rédige une réponse courte à partir d'eux, et renvoie ces passages pour que chaque réponse puisse être vérifiée.

> **Version 1.2.** Le système fonctionne de bout en bout et ses résultats sont mesurés, dont 92 % de réponses justes sur 24 questions neuves. Cette version utilise un LLM plus grand, choisi après quatre expériences. Le projet va encore évoluer : les améliorations prévues sont dans [Versions](#versions), et chacune est comparée à la précédente.

> **Projet d'apprentissage et de démonstration.** Ce n'est pas un dispositif médical. Aucun professionnel de santé n'a validé les réponses, et certaines sont fausses (voir [Résultats](#résultats)).

## Exemple

**Question :** Combien de comprimés de Spifen 400 peut-on prendre au maximum sur 24 heures ?

**Réponse :** La dose maximale de **SPIFEN 400 mg** sur 24 heures est de **3 comprimés** (soit **1200 mg**), comme indiqué dans le passage **[1]**.

**Passage [1], trouvé par la recherche et donné au modèle :**

> *IBUPROFÈNE – SPIFEN 400 mg, comprimé pelliculé > 4.2 Posologie et mode d'administration > Posologie > Affections douloureuses et/ou états fébriles*
>
> 1 comprimé pelliculé à 400 mg par prise, à renouveler si nécessaire, **sans dépasser 3 comprimés à 400 mg par jour (soit 1200 mg par jour)**.
>
> Source : [RCP du Spifen 400 mg](https://annexes.cellar-c2.services.clever-cloud.com/rcp/27/66281427.html)

Le numéro [1] dans la réponse renvoie à ce passage : on peut donc vérifier la dose dans le document officiel.

Sans les passages, le modèle de la V1 (Ministral 3 3B) prenait le Spifen (ibuprofène) pour du paracétamol et répondait 4000 mg.

## Fonctionnement

```mermaid
flowchart LR
    A[Fichiers officiels] --> B[Extraction des sections]
    B --> C[Découpage<br/>2 775 passages]
    C --> D[Embeddings<br/>harrier 0.6b]
    D --> E[(Qdrant)]
    Q[Question] --> V[Embedding<br/>harrier 0.6b<br/>+ consigne de recherche]
    V --> F[Recherche sémantique<br/>20 passages]
    E --> F
    F --> T[Reranker<br/>bge-reranker-v2-m3<br/>garde les 5 meilleurs]
    T --> G[Prompt<br/>consigne du LLM + passages + question]
    G --> H[Ministral 3 8B<br/>Ollama]
    H --> R[Réponse + passages]
```

- **Périmètre :** 100 médicaments parmi les plus délivrés, un par molécule, et 5 sections de leur RCP : posologie, contre-indications, interactions, grossesse et allaitement, effets indésirables.
- **Découpage :** il suit les titres des documents. Chaque passage garde le nom du médicament et les titres de sa section.
- **Consigne de recherche :** harrier reçoit la question avec une consigne courte, qui lui demande de trouver les passages qui y répondent. Les passages, eux, sont transformés sans consigne, comme le modèle a été entraîné.
- **Reranker :** harrier compare des vecteurs calculés séparément, ce qui est rapide mais approximatif. Le reranker relit ensuite les 20 passages, chacun avec la question, et garde les 5 qui y répondent le mieux.
- **Consigne du LLM :** répondre seulement à partir des passages, vérifier le nom du médicament, et dire quand l'information manque.

## Outils

| Rôle | Outil |
|---|---|
| Embeddings | [harrier-oss-v1-0.6b](https://huggingface.co/microsoft/harrier-oss-v1-0.6b), sentence-transformers, PyTorch |
| Reranker | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (cross-encoder), sentence-transformers |
| Base vectorielle | Qdrant (mode local, similarité cosinus) |
| LLM | [Ministral 3 8B Instruct](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512), quantifié (Q4_K_M), Ollama |
| Préparation des données | pandas, Beautiful Soup |
| Qualité du code | pytest (134 tests), Ruff, uv |

Tout tourne en local, sur un PC avec une carte graphique de 8 Go : environ 7 secondes par question, en moyenne sur 50 questions. Une petite partie du LLM déborde alors sur le processeur.

## Résultats

Le système est mesuré sur deux jeux de questions écrits pour le projet :

- **Validation**, 50 questions : elles servent à comparer les versions et à faire les choix.
- **Test**, 30 questions sur d'autres médicaments : elles n'ont servi qu'une fois, après le choix du modèle.

Chaque jeu contient des questions dont la réponse est connue (40 et 24) et des pièges dont la réponse n'est pas dans les documents (10 et 6).

| Question posée | Mesure | V1 | V1.1 (reranker) | V1.2 (LLM 8B) | **V1.2 (LLM 8B), jeu de test** |
|---|---|---|---|---|---|
| Le bon passage est-il trouvé ? | Recall@5 | 90 % | 98 % | 98 % | **92 %** (22 sur 24) |
| Est-il bien placé ? | MRR | 0,78 | 0,83 | 0,83 | **0,87** |
| La réponse est-elle juste ? | Réponses justes | 80 % | 82,5 % | 92,5 % | **92 %** (22 sur 24) |
| Donne-t-il une mauvaise information ? | Réponses fausses | 4 sur 40 | 2 sur 40 | 1 sur 40 | **1 sur 24** |
| Sait-il dire qu'il ne sait pas ? | Pièges bien refusés | 9 sur 10 | 9 sur 10 | 10 sur 10 | **6 sur 6** |

Une réponse ni juste ni fausse est incomplète, ou dit à tort que l'information manque. Les réponses ont été comparées aux passages par une approche mixte : jugement humain et *LLM-as-a-judge*.

### Choisir le LLM : quatre expériences

La V1.1 trouvait presque toujours le bon passage, mais le LLM le lisait parfois mal. Chaque expérience part de la V1.1, garde les mêmes passages et change un seul élément, en gras : la consigne ou le LLM.

**Résultats sur la validation (50 questions) :**

| Expérience | LLM | Consigne | Réponses justes | Pièges bien refusés | Décision |
|---|---|---|---|---|---|
| Référence (V1.1) | Ministral 3 3B | V1.1 | 33 sur 40 | 9 sur 10 | point de départ |
| 1 | Ministral 3 3B | **réécrite, avec 5 règles nouvelles** | 35 sur 40 | 7 sur 10 | rejetée : invente plus |
| 2 | Ministral 3 3B | **V1.1 + une règle : commencer par la conclusion** | 33 sur 40 | 8 sur 10 | rejetée : aucun gain |
| 3 | **Ministral 3 8B** | V1.1 | **37 sur 40** | **10 sur 10** | **gardée : c'est la V1.2** |
| 4 | **Ministral 3 14B** | V1.1 | 35 sur 40 | 10 sur 10 | rejetée : pas mieux que le 8B, et plus lourd |

**Confirmation sur le jeu de test (30 questions neuves) :** le 3B et le 8B reçoivent la même consigne (V1.1) et les mêmes passages.

| LLM | Réponses justes | Réponses fausses | Incomplètes ou sans réponse | Pièges bien refusés |
|---|---|---|---|---|
| Ministral 3 3B (V1.1) | 18 sur 24 | 3 sur 24 | 3 sur 24 | 4 sur 6 |
| **Ministral 3 8B (V1.2)** | **22 sur 24** | **1 sur 24** | **1 sur 24** | **6 sur 6** |

Sur les deux jeux réunis, le 8B réussit 8 questions de plus que le 3B et n'en perd aucune.

### Ce qui reste à améliorer

Sur le jeu de test, les deux échecs de la V1.2 ont la même cause : la recherche n'a pas trouvé le bon passage. Quand il est là, la réponse est juste 22 fois sur 22. La recherche est donc la prochaine étape.

L'erreur la plus grave concerne la morphine chez un patient avec une BPCO sévère. Le système dit que l'information manque, mais conseille quand même une surveillance, alors que le document officiel l'indique comme contre-indication.

**Limites :** les jeux de questions sont petits : sur le test, une seule réponse différente change le résultat de 4 points. Les chiffres de validation sont un peu optimistes, car les modèles ont été choisis sur ces questions : ceux du test sont les plus fiables. De plus, les questions n'ont pas été écrites par un professionnel de santé.

## Installation

Il faut Python 3.12, [uv](https://docs.astral.sh/uv/) et [Ollama](https://ollama.com/). Sous Windows et Linux, uv installe la version CUDA de PyTorch.

```bash
git clone https://github.com/raybelpro77git/rag-medicaments.git
cd rag-medicaments
uv sync
ollama pull ministral-3:8b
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

Comparer un autre LLM sur les mêmes passages, avec son nom dans Ollama et un nom d'expérience :

```bash
uv run python -m rag_medicaments.evaluation.rejouer_reponses ministral-3:14b llm_14b
```

## Organisation du projet

```
src/rag_medicaments/
├── medicaments/   choix des 100 médicaments
├── rcp/           extraction et nettoyage des documents
├── passages/      découpage
├── vecteurs/      embeddings et index Qdrant
├── recherche/     recherche sémantique et reranker
├── generation/    prompt et appel au LLM
├── evaluation/    mesures et collecte des réponses
├── rag.py         le système complet
└── poser_question.py   la commande pour poser une question
data/evaluation/   questions, réponses et verdicts
├── experiences/   réponses de chaque expérience
└── test/          réponses sur le jeu de test
tests/             même organisation que src/
```

## Versions

- [x] **V1 :** recherche sémantique et réponses rédigées par un LLM local, évaluées
- [x] **V1.1 :** reranker, pour trouver plus souvent le bon passage
- [x] **V1.2 :** LLM plus grand, choisi par des expériences et confirmé sur un jeu de test

**Améliorations prévues :**

- [ ] Recherche hybride, par le sens et par les mots exacts, pour les passages encore manqués
- [ ] Fine-tuning avec LoRA
- [ ] Démo en ligne : API et interface React

## Données

Les documents viennent de sources publiques françaises : la base de données publique des médicaments, Open Medic et l'ANSM. Leur texte n'est pas redistribué ici, à part de courts extraits cités en exemple ou dans le jeu d'évaluation.
