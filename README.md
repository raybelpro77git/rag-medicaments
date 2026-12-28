# RAG médicaments

Un système de questions-réponses pour les professionnels de santé, fondé sur les RCP (résumés des caractéristiques du produit), les documents officiels des médicaments en France.

Il cherche les passages utiles, rédige une réponse courte à partir d'eux, et renvoie ces passages pour que chaque réponse puisse être vérifiée.

> **Version 1.4.** Le système fonctionne de bout en bout et ses résultats sont mesurés, dont 23 réponses justes sur 24 questions de test. Cette version classe mieux les passages : deux modèles donnent chacun leur classement, et le système combine les deux au lieu de garder seulement l'avis du dernier. Le projet va encore évoluer : les améliorations prévues sont dans [Versions](#versions), et chacune est comparée à la précédente.

> **Projet d'apprentissage et de démonstration.** Ce n'est pas un dispositif médical. Aucun professionnel de santé n'a validé les réponses, et certaines sont fausses (voir [Résultats](#résultats)).

## Exemple

**Question :** Combien de comprimés de Spifen 400 peut-on prendre au maximum sur 24 heures ?

**Réponse :** La dose maximale autorisée de **SPIFEN 400 mg** par jour est de **3 comprimés** (soit **1200 mg**), comme indiqué dans le passage **[1]**.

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
    X[(Dictionnaire<br/>3 055 marques)] --> M
    Q[Question] --> M[Ajout des molécules<br/>Plavix → Plavix #40;clopidogrel#41;]
    M --> V[Embedding<br/>harrier 0.6b<br/>+ consigne de recherche]
    V --> F[Recherche sémantique<br/>20 passages]
    E --> F
    F --> T[Reranker<br/>bge-reranker-v2-m3<br/>reclasse les 20 passages]
    F --> U[Fusion des deux classements<br/>RRF<br/>garde les 5 meilleurs]
    T --> U
    U --> G[Prompt<br/>consigne du LLM + passages<br/>+ question complétée]
    G --> H[Ministral 3 8B<br/>Ollama]
    H --> R[Réponse + passages]
```

- **Périmètre :** 100 médicaments parmi les plus délivrés, un par molécule, et 5 sections de leur RCP : posologie, contre-indications, interactions, grossesse et allaitement, effets indésirables.
- **Découpage :** il suit les titres des documents. Chaque passage garde le nom du médicament et les titres de sa section.
- **Noms de marque :** un dictionnaire, construit à partir de la base publique des médicaments, donne la molécule de 3 055 marques. Elle est écrite à côté de la marque, et la question complétée sert à la recherche, au reranker et au LLM (*query expansion*).
- **Consigne de recherche :** harrier reçoit la question avec une consigne courte, qui lui demande de trouver les passages qui y répondent. Les passages, eux, sont transformés sans consigne, comme le modèle a été entraîné.
- **Reranker :** harrier compare des vecteurs calculés séparément, ce qui est rapide mais approximatif. Le reranker relit ensuite les 20 passages, chacun avec la question, et les reclasse.
- **Fusion des classements :** chaque passage gagne des points selon sa place chez harrier et chez le reranker (*Reciprocal Rank Fusion*, RRF). Les 5 meilleurs sont donnés au LLM.
- **Consigne du LLM :** répondre seulement à partir des passages, vérifier le nom du médicament, prévenir si la marque manque et que la réponse vient d'un autre médicament avec la même molécule, et dire quand l'information manque.

## Outils

| Rôle | Outil |
|---|---|
| Embeddings | [harrier-oss-v1-0.6b](https://huggingface.co/microsoft/harrier-oss-v1-0.6b), sentence-transformers, PyTorch |
| Reranker | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (cross-encoder), sentence-transformers |
| Base vectorielle | Qdrant (mode local, similarité cosinus) |
| LLM | [Ministral 3 8B Instruct](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512), quantifié (Q4_K_M), Ollama |
| Préparation des données | pandas, Beautiful Soup |
| Qualité du code | pytest (156 tests), Ruff, uv |

Tout tourne en local, sur un PC avec une carte graphique de 8 Go : environ 7 secondes par question, en moyenne sur 50 questions. Une petite partie du LLM déborde alors sur le processeur.

## Résultats

Le système est mesuré sur trois jeux de questions écrits pour le projet :

- **Validation**, 50 questions : elles servent à comparer les versions et à faire les choix.
- **Recherche**, 112 questions difficiles : elles servent à améliorer la recherche.
- **Test**, 30 questions sur d'autres médicaments, posées une seule fois à chaque version finale. Leurs résultats peuvent montrer quelle partie améliorer, mais aucun réglage n'est fait sur ces questions.

La validation et le test contiennent des questions dont la réponse est connue (40 et 24) et des pièges (10 et 6) : le système doit reconnaître que l'information manque.

**Sur la validation :**

| Question posée | Mesure | V1 | V1.1 (reranker) | V1.2 (LLM 8B) | V1.3 (noms de marque) | **V1.4 (fusion)** |
|---|---|---|---|---|---|---|
| Le bon passage est-il trouvé ? | Recall@5 | 90 % | 98 % | 98 % | 98 % | **98 %** |
| Est-il bien placé ? | MRR | 0,78 | 0,83 | 0,83 | 0,83 | **0,85** |
| La réponse est-elle juste ? | Réponses justes | 32 sur 40 | 33 sur 40 | 37 sur 40 | 37 sur 40 | **37 sur 40** |
| Donne-t-il une mauvaise information ? | Réponses fausses | 4 sur 40 | 2 sur 40 | 1 sur 40 | 1 sur 40 | **0 sur 40** |
| Sait-il dire que l'information manque ? | Pièges réussis | 9 sur 10 | 9 sur 10 | 10 sur 10 | 10 sur 10 | **10 sur 10** |

**Sur le jeu de test :**

| Mesure | V1.1 (LLM 3B) | V1.2 (LLM 8B) | V1.3 (noms de marque) | **V1.4 (fusion)** |
|---|---|---|---|---|
| Recall@5 | 22 sur 24 | 22 sur 24 | 23 sur 24 | **24 sur 24** |
| MRR | 0,87 | 0,87 | 0,91 | **0,85** |
| Réponses justes | 18 sur 24 | 22 sur 24 | 23 sur 24 | **23 sur 24** |
| Réponses fausses | 3 sur 24 | 1 sur 24 | 0 sur 24 | **1 sur 24** |
| Pièges réussis | 4 sur 6 | 6 sur 6 | 6 sur 6 | **6 sur 6** |

Sur le test, la V1.4 trouve le bon passage pour toutes les questions, mais le place un peu moins haut que la V1.3. Elle corrige une réponse et en perd une autre, sur la dose maximale d'allopurinol chez un patient dont les reins fonctionnent mal. La clairance mesure ce fonctionnement : ici, elle est de 35 mL/min.

| | Ligne du tableau utilisée | Dose maximale |
|---|---|---|
| Ce qu'il fallait lire | clairance entre 20 et 40 mL/min | **100 mg par jour** |
| Ce que le LLM a lu | clairance entre 40 et 80 mL/min, car « 35 est proche » | **200 mg par jour** |

Le bon tableau était dans les passages : l'erreur vient de la lecture, pas de la recherche. Elle serait dangereuse, car la dose donnée est le double du maximum autorisé.

Une réponse ni juste ni fausse est incomplète, ou dit à tort que l'information manque. Les réponses ont été comparées aux passages par une approche mixte : jugement humain et *LLM-as-a-judge*.

### Améliorer la recherche : comprendre les noms de marque (V1.3)

**1. Le constat.** Sur le jeu de test, les deux échecs de la V1.2 venaient de la recherche : elle n'avait pas trouvé le bon passage. Aucun réglage ne doit se faire sur ces questions, et celles de validation étaient trop faciles pour comprendre le problème (98 % de réussite). Il en fallait donc de nouvelles.

**2. Des questions plus difficiles.** 112 nouvelles questions ont été écrites, avec quatre types de difficulté. La V1.2 en réussit au moins 89 % pour trois d'entre eux, mais seulement **38 % quand la question cite une autre marque que celle du document**.

**3. La cause.** Un soignant dit souvent « Plavix », alors que le système n'a que le document d'un générique, Clopidogrel Biogaran. Le mot « Plavix » n'y est écrit nulle part. Une recherche par mots exacts n'aurait donc rien changé.

**4. La solution.** Une étape ajoute la molécule à côté de la marque : « Plavix » devient « Plavix (clopidogrel) ».

**5. Le protocole.** Un seul élément change à chaque étape, et chaque étape est mesurée :

1. **La recherche seule** est mesurée sur les 112 questions difficiles, puis sur les 50 questions de validation, pour vérifier que rien ne se dégrade.
2. **Les réponses du LLM** sont mesurées sur les 50 questions de validation et les 24 questions sur une autre marque, en trois expériences (résultats plus bas) :
   - **expérience 5 :** la recherche utilise la question complétée, « Garder le Plavix (clopidogrel) ? », mais le LLM lit encore la question d'origine, « Garder le Plavix ? ».
   - **expérience 6 :** la recherche et le LLM utilisent tous les deux la question complétée.
   - **expérience 7 :** l'expérience 6 a révélé un risque. Quand deux médicaments ont la même molécule, le LLM peut répondre à une question sur l'un avec le document de l'autre, sans le signaler. Or leur dosage, leur forme ou l'âge minimum peuvent être différents. Une règle est donc ajoutée à la consigne : prévenir que le document demandé manque, puis nommer le médicament utilisé pour répondre.
3. **La version gardée**, celle de l'expérience 7, est mesurée une seule fois sur les 30 questions du jeu de test. On vérifie ainsi que ses bons résultats se retrouvent sur des questions qui n'ont servi à aucun réglage.

**6. Le résultat.** Presque toutes les questions sur une autre marque trouvent maintenant le bon passage :

| La question contient… | Exemple | Questions | Recall@5, V1.2 | Recall@5, V1.3 |
|---|---|---|---|---|
| **une autre marque que celle du document** | « Plavix », alors que le document est celui de Clopidogrel Biogaran | 24 | 9 sur 24 (38 %) | **23 sur 24 (96 %)** |
| d'autres mots que le document | « cacahuète » au lieu d'« arachide » | 51 | 47 sur 51 (92 %) | 46 sur 51 (90 %) |
| une abréviation | « HTA » au lieu d'« hypertension » | 19 | 17 sur 19 (89 %) | 17 sur 19 (89 %) |
| deux médicaments | « Metformine et dolutégravir ? » | 18 | 17 sur 18 (94 %) | 18 sur 18 (100 %) |
| **Total** | | **112** | **90 sur 112 (80 %)** | **104 sur 112 (93 %)** |

Sur les 24 questions qui citent une autre marque que celle du document, la V1.3 donne 19 réponses justes, 3 incomplètes et 2 fausses. Sur la validation, la recherche reste à 98 %.

### Mieux classer les passages : combiner deux avis (V1.4)

**1. Le constat.** Dans la V1.3, la recherche rate encore 8 des 112 questions difficiles : elle ne donne pas le bon passage au LLM. Chaque fois, ce passage est pourtant dans les 20 candidats de harrier, mais il n'est pas gardé dans les 5 premiers. Il y a deux cas :

- **4 fois, le reranker l'a fait sortir du top 5 :** harrier le plaçait dans les 5 premiers, dont 3 fois en 1re place, et le reranker l'a mis entre la 6e et la 16e place.
- **4 fois, aucun des deux ne le plaçait dans le top 5 :** il était entre la 6e et la 13e place chez harrier, et entre la 6e et la 16e chez le reranker.

**2. L'analyse.** Le système oubliait le classement de harrier dès que le reranker passait. Or, sur les 112 questions difficiles, harrier plaçait le bon passage plus haut que le reranker 27 fois, contre 9 fois l'inverse.

**3. La solution.** Combiner les deux classements avec la *Reciprocal Rank Fusion* ([Cormack, Clarke et Büttcher, 2009](https://doi.org/10.1145/1571941.1572114)). Chaque passage gagne `1 / (60 + sa place)` dans chaque classement. Seules les places comptent, car les scores des deux modèles ne sont pas comparables. 60 est la valeur de l'article : elle n'a pas été réglée sur les questions du projet.

**4. Le protocole.** Par rapport à la V1.3, une seule chose change : la façon de choisir les 5 passages donnés au LLM. Avant, c'étaient les 5 premiers du reranker. Maintenant, ce sont les 5 premiers du classement combiné. Les modèles, la consigne et les questions restent les mêmes. L'effet est mesuré en trois étapes :

1. **La recherche seule**, sur les 112 questions difficiles, puis sur les 50 questions de validation.
2. **Les réponses du LLM** (expérience 8, plus bas), sur les 50 questions de validation et les 24 questions sur une autre marque. La règle était fixée avant : garder la fusion seulement si elle n'ajoute aucune réponse fausse sur la validation et si les 10 pièges restent réussis.
3. **La version gardée**, une seule fois, sur les 30 questions du jeu de test.

**5. Le résultat.** La recherche place mieux le bon passage :

| 112 questions difficiles | V1.3 | V1.4 |
|---|---|---|
| Recall@5 | 104 sur 112 (93 %) | **106 sur 112 (95 %)** |
| MRR | 0,74 | **0,85** |

Le LLM donne aussi plus de réponses justes et moins de réponses fausses. Ce tableau réunit les trois jeux posés au LLM, sans les pièges :

| Questions posées au LLM | Nombre | Justes, V1.3 | Justes, V1.4 | Fausses, V1.3 | Fausses, V1.4 |
|---|---|---|---|---|---|
| Validation | 40 | 37 | 37 | 1 | **0** |
| Autre marque que celle du document | 24 | 19 | **22** | 2 | **0** |
| Test | 24 | 23 | 23 | **0** | 1 |
| **Total** | **88** | **79** | **82** | **3** | **1** |

Les autres réponses sont incomplètes, ou disent à tort que l'information manque.

### Toutes les expériences sur les réponses

Ce tableau réunit les huit expériences qui ont mesuré les réponses du LLM. Elles portent sur le choix du LLM, sa consigne (*prompt engineering*), la question qu'il reçoit et les passages qu'on lui donne. Chacune change un seul élément, en gras. Les expériences 1 à 4 partent de la V1.1. La 5 part de la V1.2, puis la 6, la 7 et la 8 ajoutent chacune un changement à la précédente. Résultats sur la validation (50 questions) :

| Expérience | LLM | Consigne (prompt) | Molécule ajoutée | Choix des 5 passages | Justes (sur 40) | Fausses | Pièges (sur 10) | Décision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Référence (V1.1) | 3B | V1.1 | non | reranker | 33 | 2 | 9 | point de départ |
| 1 | 3B | **réécrite, avec 5 règles nouvelles** | non | reranker | 35 | 2 | 7 | rejetée : invente plus |
| 2 | 3B | **V1.1 + commencer par la conclusion** | non | reranker | 33 | 2 | 8 | rejetée : aucun gain |
| 3 | **8B** | V1.1 | non | reranker | **37** | **1** | **10** | **gardée : c'est la V1.2** |
| 4 | **14B** | V1.1 | non | reranker | 35 | 1 | 10 | rejetée : pas mieux que le 8B, et plus lourd |
| 5 | 8B | V1.1 | **pour la recherche** | reranker | 36 | 2 | 10 | rejetée : une réponse fausse de plus |
| 6 | 8B | V1.1 | **pour la recherche et le LLM** | reranker | 37 | 2 | 9 | rejetée : un piège raté |
| 7 | 8B | **V1.1 + prévenir si la marque manque** | pour la recherche et le LLM | reranker | **37** | **1** | **10** | **gardée : c'est la V1.3** |
| 8 | 8B | V1.1 + prévenir si la marque manque | pour la recherche et le LLM | **fusion harrier + reranker** | **37** | **0** | **10** | **gardée : c'est la V1.4** |

Tous les LLM sont des Ministral 3.

**Un changement d'attente à connaître :** le piège sur l'Efferalgan demandait un refus, car le système n'a pas le document de ce médicament. Depuis l'expérience 7, il est réussi si le système prévient que ce document manque, puis donne la bonne dose d'un autre médicament au paracétamol. Ce choix a été fait après avoir vu la réponse de l'expérience 6, qui était mauvaise dans les deux cas : elle ne prévenait pas et inversait une règle de sécurité.

### Ce qui reste à améliorer

- **Les nombres, les limites et les exceptions.** C'est le point faible principal. Le LLM a le bon passage, mais compare parfois mal un nombre à une limite, ou lit la mauvaise ligne d'un tableau. Dans le cas de l'allopurinol, l'erreur serait dangereuse.
- **Les cas que le document ne couvre pas.** Le LLM étend parfois un conseil à une situation dont le passage ne parle pas, au lieu de le signaler.
- **Le classement des passages.** Il reste 6 questions difficiles sur 112 où le bon passage n'est pas dans les 5 premiers.
- **L'avertissement sur la marque.** Il n'apparaît pas à chaque fois.

**Limites :** les jeux de questions sont petits : sur le test, une seule réponse différente change le résultat de 4 points. Les chiffres de validation sont un peu optimistes, car les choix ont été faits sur ces questions : ceux du test sont les plus fiables. De plus, les questions n'ont pas été écrites par un professionnel de santé.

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
uv run python -m rag_medicaments.recherche.preparer_marques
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
uv run python -m rag_medicaments.evaluation.evaluer_recherche --questions data/evaluation/questions_recherche.jsonl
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
├── recherche/     dictionnaire des marques, recherche sémantique et reranker
├── generation/    prompt et appel au LLM
├── evaluation/    mesures et collecte des réponses
├── rag.py         le système complet
└── poser_question.py   la commande pour poser une question
data/evaluation/   questions, réponses et verdicts
├── experiences/   réponses de chaque expérience
├── noms/          réponses sur les noms de marque
└── test/          réponses sur le jeu de test
tests/             même organisation que src/
```

## Versions

- [x] **V1 :** recherche sémantique et réponses rédigées par un LLM local, évaluées
- [x] **V1.1 :** reranker, pour trouver plus souvent le bon passage
- [x] **V1.2 :** LLM plus grand, choisi par des expériences et confirmé sur un jeu de test
- [x] **V1.3 :** noms de marque reliés à leur molécule
- [x] **V1.4 :** classements de harrier et du reranker combinés

**Améliorations prévues :**

- [ ] Fine-tuning avec LoRA, pour mieux lire les nombres, les limites et les exceptions
- [ ] Démo en ligne : API et interface React

## Données

Les documents viennent de sources publiques françaises : la base de données publique des médicaments, Open Medic et l'ANSM. Leur texte n'est pas redistribué ici, à part de courts extraits cités en exemple ou dans le jeu d'évaluation.
