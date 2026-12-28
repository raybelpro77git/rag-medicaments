# RAG médicaments

Un système de questions-réponses pour les professionnels de santé, fondé sur les RCP (résumés des caractéristiques du produit), les documents officiels des médicaments en France.

Il cherche les passages utiles, rédige une réponse courte à partir d'eux, et renvoie ces passages pour que chaque réponse puisse être vérifiée.

> **Version 1.1.** Le système fonctionne de bout en bout et ses résultats sont mesurés. Cette version ajoute un reranker, qui trie les passages trouvés. Le projet va encore évoluer : les améliorations prévues sont dans [Versions](#versions), et chacune est comparée à la précédente.

> **Projet d'apprentissage et de démonstration.** Ce n'est pas un dispositif médical. Aucun professionnel de santé n'a validé les réponses, et certaines sont fausses (voir [Résultats](#résultats)).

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
    V --> F[Recherche sémantique<br/>20 passages]
    E --> F
    F --> T[Reranker<br/>bge-reranker-v2-m3<br/>garde les 5 meilleurs]
    T --> G[Prompt<br/>consigne du LLM + passages + question]
    G --> H[Ministral 3 3B<br/>Ollama]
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
| LLM | [Ministral 3 3B Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512), quantifié (Q4_K_M), Ollama |
| Préparation des données | pandas, Beautiful Soup |
| Qualité du code | pytest (125 tests), Ruff, uv |

Tout tourne en local, sur une carte graphique de 8 Go.

## Résultats

Mesurés sur un jeu d'évaluation écrit pour le projet : 40 questions dont la réponse est connue, et 10 questions pièges dont la réponse n'est pas dans les documents. Les questions ont été écrites avant de lancer la recherche.

| Question posée | Mesure | V1 | V1.1 (reranker) |
|---|---|---|---|
| Le bon passage est-il trouvé ? | Recall@5 | 90 % | **98 %** (39 sur 40) |
| Est-il bien placé ? | MRR | 0,78 | **0,83** |
| La réponse est-elle juste ? | Réponses justes | 80 % (32 sur 40) | **82,5 %** (33 sur 40) |
| Est-elle fausse ? | Réponses fausses | 10 % (4 sur 40) | **5 %** (2 sur 40) |
| Sait-il dire qu'il ne sait pas ? | Pièges bien refusés | 9 sur 10 | 9 sur 10 |

Les autres réponses sont incomplètes, ou disent que l'information manque. Les réponses ont été comparées aux passages par une approche mixte : jugement humain et *LLM-as-a-judge*.

**Ce que le reranker change :** il retrouve les 4 bons passages que la V1 ratait, surtout pour les contre-indications et les effets indésirables. Il est en revanche moins bon sur les interactions entre médicaments, où il perd un passage.

**D'où viennent les erreurs de la V1.1 ?**

| | Réponse juste | Pas juste |
|---|---|---|
| Bon passage trouvé | 33 | 6 (erreurs du LLM) |
| Bon passage absent | 0 | 1 (erreur de la recherche) |

La recherche n'est donc plus le problème principal : la prochaine étape est d'aider le LLM à mieux lire les passages.

Le LLM lit parfois mal un seuil, ou se contredit dans sa réponse. Par exemple, pour une clairance de la créatinine de 5 mL/min, il a utilisé la ligne « 10-50 mL/min » au lieu de « <10 mL/min ».

**Limites :** le jeu d'évaluation est petit : avec 40 questions, une seule réponse différente change le résultat de 2,5 points. Un petit écart entre deux versions peut donc être dû au hasard. Le reranker a aussi été choisi sur ces mêmes questions, ce qui peut l'avantager un peu. De plus, elles n'ont pas été écrites par un professionnel de santé.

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
├── recherche/     recherche sémantique et reranker
├── generation/    prompt et appel au LLM
├── evaluation/    mesures et collecte des réponses
├── rag.py         le système complet
└── poser_question.py   la commande pour poser une question
data/evaluation/   questions, réponses et verdicts
tests/             même organisation que src/
```

## Versions

- [x] **V1 :** recherche sémantique et réponses rédigées par un LLM local, évaluées
- [x] **V1.1 :** reranker, pour trouver plus souvent le bon passage

**Améliorations prévues :**

- [ ] Meilleure consigne et meilleure présentation des tableaux, pour réduire les erreurs de lecture du LLM
- [ ] Recherche hybride, par le sens et par les mots exacts
- [ ] Fine-tuning avec LoRA
- [ ] Démo en ligne : API et interface React

## Données

Les documents viennent de sources publiques françaises : la base de données publique des médicaments, Open Medic et l'ANSM. Leur texte n'est pas redistribué ici, à part de courts extraits cités en exemple ou dans le jeu d'évaluation.
