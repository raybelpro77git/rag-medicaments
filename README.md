# RAG médicaments

Un système de questions-réponses pour les professionnels de santé, fondé sur les RCP (résumés des caractéristiques du produit), les documents officiels des médicaments en France.

Il cherche les passages utiles, rédige une réponse courte à partir d'eux, et renvoie ces passages pour que chaque réponse puisse être vérifiée.

![Page de la démo : la réponse à gauche, les passages du RCP à droite](docs/demo.png)

> **Version 1.5.** Le système fonctionne de bout en bout, avec une interface web, et ses résultats sont mesurés : 23 réponses justes sur 24 questions de test avec le LLM local. Cette version ajoute une API et une interface où chaque réponse s'affiche à côté des passages qui permettent de la vérifier. Chaque étape du projet est comparée à la précédente (voir [Versions](#versions)).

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
| API | FastAPI, uvicorn |
| Interface | React, TypeScript, Material UI, Vite |
| LLM en ligne, au choix | le même Ministral 3 8B, par l'API de Mistral |
| Préparation des données | pandas, Beautiful Soup |
| Qualité du code | pytest (218 tests), Ruff, uv ; Vitest et Oxlint pour l'interface |

Par défaut, tout tourne en local, sur un PC avec une carte graphique de 8 Go : environ 7 secondes par question, en moyenne sur 50 questions. Une petite partie du LLM déborde alors sur le processeur.

## Résultats

Le système complet est mesuré sur trois jeux de questions écrits pour le projet. Un quatrième jeu, décrit plus bas, mesure seulement la lecture du LLM. Les trois premiers sont :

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

### Faut-il faire un fine-tuning du LLM ? Mesurer avant de décider

**1. Le constat.** Dans la V1.4, la recherche trouve presque toujours le bon passage. Les erreurs qui restent viennent surtout de la lecture : le LLM a le bon passage, mais le comprend mal. L'idée était donc de faire un *fine-tuning* de Ministral 8B, c'est-à-dire de continuer son entraînement sur des exemples du projet. La méthode prévue était LoRA (*Low-Rank Adaptation*), qui garde le modèle intact et n'entraîne que de petites tables ajoutées à côté des siennes.

**2. Le problème.** La V1.4 donne déjà 37 réponses justes sur les 40 questions du jeu de validation, et 22 sur les 24 du jeu « autre marque ». Il reste donc 5 erreurs en tout, dont 4 erreurs de lecture. C'est trop peu pour prouver qu'un fine-tuning apporte quelque chose : réparer 2 réponses pourrait être un hasard.

**3. Un nouveau jeu de questions.** Les erreurs de Ministral 8B dans les versions V1.2 à V1.4 ont été relues, sans utiliser le jeu de test. Elles se rangent en quatre difficultés. 120 questions ont été écrites, 30 par difficulté, sur **40 molécules qui ne sont pas dans le RAG** :

| Ce que le LLM doit savoir faire | Exemple de question | Pourquoi il peut se tromper |
|---|---|---|
| Comparer un nombre à une limite | « Kaliémie à 4,8 mmol/l : je peux prescrire du Kayexalate ? » | Le document l'interdit en dessous de 5. Le LLM doit voir que 4,8 est plus petit que 5, donc répondre non. |
| Trouver une information présente | « Progestan et allergie à la cacahuète ? » | Le document l'interdit en cas d'allergie « à l'arachide », le nom médical de la cacahuète. Le LLM risque de ne pas faire le lien et de dire que l'information manque. |
| Ne pas mélanger les médicaments | « Dose maximale de telmisartan dans l'hypertension ? » | Un autre passage donne la dose maximale du losartan, un médicament proche. Le LLM risque de donner cette dose à la place. |
| Respecter une condition ou une exception | « Un patient cœliaque peut-il prendre du Diamox ? » | Le document interdit le Diamox en cas d'allergie au blé, mais fait une exception pour la maladie cœliaque. Le LLM risque d'oublier l'exception et de répondre non. |

Pour mesurer seulement la lecture, la recherche n'intervient pas : le LLM reçoit 5 passages choisis à l'avance, dont le bon. 150 autres molécules ont été réservées à un éventuel fine-tuning. Aucune molécule n'est commune à deux groupes, pour que le modèle ne puisse pas avoir déjà vu une réponse.

**4. Les règles, fixées avant de voir les résultats.**

- **Faire un fine-tuning seulement si Ministral 8B fait au moins 15 erreurs** : réponses fausses, incomplètes ou refus à tort.
- **Garder LoRA seulement s'il gagne au moins 8 réponses justes**, sans réponse fausse en plus et sans dégrader le RAG complet.

**Pourquoi 8 ?** Pour écarter le hasard. Un fine-tuning répare des réponses, mais peut aussi en abîmer. S'il en répare 10 et en abîme 2, soit un gain de 8, un tel écart arriverait par hasard moins de 5 fois sur 100 (test de McNemar). S'il en répare 5 et en abîme 2, on ne peut rien conclure.

**Pourquoi 15 ?** Parce que l'effort doit en valoir la peine. Un fine-tuning demande d'écrire des centaines d'exemples et de louer un GPU. Avec 15 erreurs, il faut déjà en réparer plus de la moitié pour gagner 8 réponses. Avec moins, on paierait ce coût avec peu de chances de prouver un progrès.

**5. Le résultat.** Ministral 8B lit mieux que prévu, avec **108 réponses justes sur 119** :

| Difficulté | Justes | Fausses | Incomplètes | Refus à tort |
|---|---|---|---|---|
| Ne pas mélanger les médicaments | 29 sur 29 | 0 | 0 | 0 |
| Trouver une information présente | 28 sur 30 | 0 | 1 | 1 |
| Comparer un nombre à une limite | 27 sur 30 | 3 | 0 | 0 |
| Respecter une condition ou une exception | **24 sur 30** | 3 | 3 | 0 |
| **Total** | **108 sur 119** | **6** | **4** | **1** |

Une question a été retirée après lecture des réponses : le découpage avait fait perdre un titre à un passage, qui devenait trompeur.

**6. La décision.** Avec 11 erreurs, moins que les 15 demandées, **pas de fine-tuning pour Ministral 8B**. Cette décision dépend en partie du jugement : dans 5 réponses, le LLM dit d'abord que l'information manque, puis donne la bonne. Elles ont été comptées justes, comme dans les évaluations précédentes ; comptées comme des erreurs, elles auraient mené à 16.

**7. Et le petit modèle ?** La même question se posait pour Ministral 3B, presque trois fois plus petit : après un fine-tuning, pourrait-il remplacer le 8B, en étant plus rapide et moins cher à déployer ? Il a été mesuré sur les mêmes 119 questions, avec le même seuil de 15 erreurs. Une règle a été ajoutée avant la mesure : pour remplacer le 8B, il lui faut au moins 105 réponses justes et pas plus de 6 fausses.

| 119 questions de lecture | Justes | Fausses | Incomplètes | Refus à tort | Erreurs au total |
|---|---|---|---|---|---|
| Ministral 8B | **108** | **6** | 4 | 1 | **11** |
| Ministral 3B | 106 | 8 | 5 | 0 | 13 |

Avec 13 erreurs, **pas de fine-tuning non plus pour le 3B**. Il ne remplace pas le 8B tel quel, car il donne 8 réponses fausses. Là aussi, le jugement compte : 4 réponses douteuses ont été comptées justes.

**8. Ce que ces deux mesures ne disent pas.** Dans les 119 questions, le bon passage est toujours donné. Elles mesurent la lecture, mais pas le reste du travail du LLM dans le RAG : reconnaître que l'information manque, répondre quand le bon passage est absent, ou prévenir que le document d'une marque n'existe pas. Or le 3B était nettement moins bon que le 8B sur le jeu de test (18 réponses justes contre 22, et 4 pièges sur 6 contre 6), avec l'ancienne recherche et l'ancienne consigne. Il n'avait jamais été mesuré avec la V1.4.

**9. Une deuxième question, avec sa propre règle.** Le 3B peut-il remplacer le 8B dans le RAG complet, pour répondre plus vite et à moindre coût ? On compte cette fois les erreurs sur trois jeux séparés, soit 193 questions :

| Jeu de questions | Nombre | Ce qu'il mesure | Erreurs du 8B |
|---|---|---|---|
| **Lecture** | 119 | la lecture seule, avec le bon passage toujours donné | 11 |
| **Validation** | 40, plus 10 pièges | le RAG complet, sur les questions courantes | 3, et aucun piège raté |
| **Autre marque** | 24 | le RAG complet, quand la question cite une autre marque que celle du document | 2 |

Les 24 questions « autre marque » viennent des 112 questions difficiles du jeu de recherche. Le jeu de test n'est pas utilisé. Le 8B fait donc 16 erreurs en tout. La règle a été écrite avant la mesure :

- **24 erreurs ou plus pour le 3B :** l'écart est d'au moins 8, donc le combler serait un progrès prouvable. On fait un fine-tuning du 3B avec LoRA.
- **Moins de 24 :** l'écart est trop petit pour être prouvé. Pas de fine-tuning : le choix se fait sur la vitesse et les réponses fausses.

Cette deuxième question n'efface pas la première : sur la lecture seule, le fine-tuning n'était pas justifié.

**10. Le résultat.** Le 3B fait **20 erreurs, contre 16 pour le 8B** :

| Questions | Nombre | Erreurs, 8B | Erreurs, 3B | Fausses, 8B | Fausses, 3B |
|---|---|---|---|---|---|
| Lecture | 119 | 11 | 13 | 6 | 8 |
| Validation | 40 | 3 | 3 | 0 | 1 |
| Autre marque que celle du document | 24 | 2 | 4 | 0 | 2 |
| Pièges | 10 | 0 | 0 | 0 | 0 |
| **Total** | **193** | **16** | **20** | **6** | **11** |

Le nouveau système aide beaucoup le petit modèle. Sur la validation, le même 3B passe de 33 réponses justes dans la V1.1 à 37 dans la V1.4, et de 9 à 10 pièges réussis. Son retard venait donc en partie de la recherche et de la consigne, pas seulement de sa taille.

**11. La décision.** Avec 20 erreurs, moins que les 24 demandées, **pas de fine-tuning pour le 3B**. Il faut lire ce résultat avec trois précautions :

- **Un petit écart n'est pas une égalité.** 4 erreurs de différence ne prouvent pas que le 8B est meilleur, mais ne prouvent pas non plus que les deux se valent.
- **Les erreurs du 3B sont plus graves.** Il donne 11 réponses fausses, contre 6. Pour un professionnel de santé, une information fausse est pire qu'un refus. Par exemple, il dit qu'une hausse de 10 à 18 % de la dose d'insuline « est nécessaire », alors que le document dit qu'elle « peut être nécessaire ».
- **Le jugement compte.** 5 réponses discutables du RAG ont été comptées justes. Comptées toutes comme des erreurs, elles auraient mené à 25, au-dessus du seuil.

Il reste un critère à mesurer : la vitesse.

**12. Le dernier critère : la vitesse.** Les deux LLM répondent aux mêmes 20 questions, avec les mêmes passages et sur la même carte graphique (*benchmark* de latence). Seul le LLM est chronométré, sans la recherche. La règle a été écrite avant cette mesure :

- **Attente médiane du 8B de 10 secondes ou moins :** on garde le 8B, qui donne moins de réponses fausses.
- **Plus de 10 secondes, avec un 3B au moins 2 fois plus rapide :** le 3B est proposé en option rapide, et le 8B reste le choix par défaut.
- **Plus de 10 secondes, avec un 3B moins de 2 fois plus rapide :** on garde le 8B, car le gain ne vaut pas les erreurs en plus.

Le seuil de 10 secondes est un choix du projet, pas une norme. Il n'a pas été fixé à l'aveugle : le système complet avec le 8B prenait déjà environ 7 secondes par question. Le résultat probable était donc connu, et la mesure sert surtout à chiffrer le gain du 3B.

| 20 questions, valeurs médianes sauf la plus longue attente | Ministral 8B | Ministral 3B |
|---|---|---|
| Temps avant le premier mot | 0,6 s | **0,3 s** |
| Temps total de la réponse | 2,3 s | **0,7 s** |
| Attente la plus longue | 3,3 s | **1,3 s** |
| Tokens écrits par seconde | 40 | **165** |
| Part du modèle sur la carte graphique | 85 % | **100 %** |

**13. La décision finale : Ministral 8B reste le LLM du système, sans LoRA.** Il répond en 2,3 secondes, bien en dessous des 10 secondes fixées. Le 3B répond environ 3 fois plus vite, mais on gagnerait 1,6 seconde en échange de 11 réponses fausses au lieu de 6. Pour des questions sur les médicaments, l'échange n'en vaut pas la peine.

Ce choix vaut pour un utilisateur à la fois, sur cette carte de 8 Go. Une partie de l'avance du 3B vient aussi de la carte : il y tient en entier, alors que 15 % du 8B débordent sur le processeur. Avec une carte plus grande, l'écart serait sans doute plus petit. Avec beaucoup d'utilisateurs en même temps, il faudrait refaire la mesure.

**Ce que cette étude a apporté :** elle a évité un fine-tuning coûteux dont le gain n'aurait probablement pas pu être prouvé. Elle suggère aussi que le reste du système compte autant que la taille du LLM : avec une meilleure recherche et une meilleure consigne, le même petit modèle passe de 33 à 37 réponses justes sur 40. Cet écart de 4 est encourageant, mais trop petit pour être une preuve.

### Le même LLM, par l'API de Mistral

**1. La question.** Une démo en ligne ne peut pas utiliser le PC du projet. Louer une carte graphique en continu coûterait environ 290 dollars par mois. L'API de Mistral propose le même Ministral 3 8B pour 0,15 dollar par million de tokens, soit environ 0,30 dollar pour 1 000 questions. Mais la version locale est compressée (Q4_K_M), et celle de l'API peut être différente : répond-elle aussi bien ?

**2. Le protocole.** Les mêmes questions, les mêmes passages et la même consigne. Seul l'endroit où tourne le LLM change. La règle a été écrite avant la mesure : adopter l'API si elle fait aussi bien que le modèle local, à une réponse près.

**3. Le résultat.**

| | Règle | En local | Par l'API |
|---|---|---|---|
| Réponses justes, validation | | 37 sur 40 | **39 sur 40** |
| Réponses justes, autre marque | | 22 sur 24 | 22 sur 24 |
| **Réponses justes au total** | 58 minimum | 59 | **61** |
| **Réponses fausses** | 1 au plus | **0** | 1 |
| **Pièges réussis** | 10 sur 10 | 10 sur 10 | 10 sur 10 |

**4. La décision.** La règle est respectée : **l'API de Mistral est adoptée pour une démo en ligne**. Les 2 réponses justes de plus ne prouvent pas que l'API est meilleure, car l'écart est trop petit. De plus, l'API ne donne pas toujours la même réponse mot pour mot à la même question, même avec une température de 0 : ces chiffres peuvent donc varier un peu d'une mesure à l'autre.

**La réponse fausse est à connaître :** pour un patient dont l'estomac saigne, le LLM conseille de donner Plavix « avec prudence », alors que c'est contre-indiqué. La recherche n'avait pas trouvé le passage sur les contre-indications. C'est pourquoi la démo affiche un avertissement et un lien vers chaque RCP.

### Toutes les expériences sur les réponses

Ce tableau réunit les dix expériences qui ont mesuré les réponses du LLM. Elles portent sur le choix du LLM, sa consigne (*prompt engineering*), la question qu'il reçoit et les passages qu'on lui donne. Chacune change un seul élément, en gras. Les expériences 1 à 4 partent de la V1.1. La 5 part de la V1.2, puis la 6, la 7 et la 8 ajoutent chacune un changement à la précédente. La 9 et la 10 partent de la 8. Résultats sur la validation (50 questions) :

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
| 9 | **3B** | V1.1 + prévenir si la marque manque | pour la recherche et le LLM | fusion harrier + reranker | 37 | 1 | 10 | rejetée : plus rapide, mais plus de réponses fausses |
| 10 | **8B, par l'API de Mistral** | V1.1 + prévenir si la marque manque | pour la recherche et le LLM | fusion harrier + reranker | **39** | **0** | **10** | gardée pour une démo en ligne |

Tous les LLM sont des Ministral 3.

**Un changement d'attente à connaître :** le piège sur l'Efferalgan demandait un refus, car le système n'a pas le document de ce médicament. L'expérience 7 a ajouté à la consigne une règle : prévenir quand le document d'une marque manque (*prompt engineering*). Depuis, le piège est réussi si le système prévient que ce document manque, puis donne la bonne dose d'un autre médicament au paracétamol. Ce choix a été fait après avoir vu la réponse de l'expérience 6, qui était mauvaise dans les deux cas : elle ne prévenait pas et inversait une règle de sécurité.

### Ce qui reste à améliorer

- **Les exceptions et les limites.** C'est le point faible principal : 9 des 11 erreurs sur les 119 questions de lecture. Le LLM a le bon passage, mais comprend parfois une exception à l'envers ou compare mal un nombre à une limite. Dans le cas de l'allopurinol, l'erreur serait dangereuse. *Pistes :* demander au LLM de citer la phrase exacte du document avant de conclure (*prompt engineering*), et faire comparer les nombres par du code plutôt que par le LLM.
- **Les cas que le document ne couvre pas.** Le LLM étend parfois un conseil à une situation dont le passage ne parle pas, au lieu de le signaler. *Pistes :* montrer dans la consigne un exemple où l'information manque (*few-shot prompting*), puis vérifier chaque phrase de la réponse avec les passages.
- **Le classement des passages.** Il reste 6 questions difficiles sur 112 où le bon passage n'est pas dans les 5 premiers. *Pistes :* donner plus de 5 passages au LLM, ou ajouter une recherche par mots exacts (*BM25*) aux deux classements actuels.
- **L'avertissement sur la marque.** Il n'apparaît pas à chaque fois. *Piste :* l'afficher avec du code, qui sait déjà quelle marque est citée et de quels médicaments viennent les passages.

Ces pistes ne sont pas encore testées. Chacune sera mesurée seule, comme les expériences précédentes.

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

### Lancer la démo

Construire l'interface une seule fois ([Node.js](https://nodejs.org) 22.12 ou plus récent) :

```bash
npm --prefix interface install
npm --prefix interface run build
```

Lancer l'API et l'interface, avec Ollama ouvert :

```bash
uv run uvicorn --factory rag_medicaments.api.application:creer_application
```

La démo est sur http://127.0.0.1:8000, et la documentation de l'API sur http://127.0.0.1:8000/docs. Une fois les modèles téléchargés, tout fonctionne **sans internet** : il suffit de mettre la variable `HF_HUB_OFFLINE=1`.

Pour utiliser l'API de Mistral à la place d'Ollama, créer un fichier `.env` à la racine du projet, puis lancer la même commande avec `uv run --env-file .env` :

```
FOURNISSEUR_LLM=mistral
MISTRAL_API_KEY=votre_clé
```

Trois autres variables limitent l'usage et le coût :

| Variable | Par défaut | Rôle |
|---|---|---|
| `QUESTIONS_PAR_VISITEUR` | `10` | questions permises par jour à un visiteur |
| `QUESTIONS_PAR_JOUR` | `200` | questions permises par jour à tous les visiteurs |
| `DEMO_ACTIVE` | `oui` | `non` refuse toutes les questions, sans arrêter la page |

### Poser une question dans le terminal

```bash
uv run python -m rag_medicaments.poser_question "Combien de comprimés de Spifen 400 peut-on prendre au maximum sur 24 heures ?"
```

La réponse s'affiche, suivie des 5 passages donnés au LLM et du lien vers chaque RCP.

### Lancer les évaluations et les tests

```bash
uv run python -m rag_medicaments.evaluation.evaluer_recherche
uv run python -m rag_medicaments.evaluation.evaluer_recherche --questions data/evaluation/questions_recherche.jsonl
uv run python -m rag_medicaments.evaluation.collecter_reponses
uv run pytest
npm --prefix interface test
```

Comparer un autre LLM sur les mêmes passages, avec son nom dans Ollama et un nom d'expérience :

```bash
uv run python -m rag_medicaments.evaluation.rejouer_reponses ministral-3:14b llm_14b
```

Mesurer la lecture d'un LLM. La première commande choisit les 190 molécules et prépare leurs passages :

```bash
uv run python -m rag_medicaments.lecture.preparer_groupes
uv run python -m rag_medicaments.evaluation.rejouer_reponses ministral-3:8b sans_lora --reponses data/lecture/questions_mesure.jsonl --passages data/processed/passages_lecture.jsonl --dossier data/lecture/reponses
```

Comparer la vitesse de plusieurs LLM sur 20 questions :

```bash
uv run python -m rag_medicaments.evaluation.mesurer_vitesse ministral-3:8b ministral-3:3b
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
├── lecture/       choix des molécules qui mesurent ou entraînent la lecture
├── api/           API REST, limites d'usage et choix du LLM
├── rag.py         le système complet
└── poser_question.py   la commande pour poser une question
interface/         page web de la démo, en React
data/evaluation/   questions, réponses et verdicts
├── experiences/   réponses de chaque expérience
├── noms/          réponses sur les noms de marque
└── test/          réponses sur le jeu de test
data/lecture/      molécules, questions de lecture et réponses jugées
tests/             même organisation que src/
```

## Versions

- [x] **V1 :** recherche sémantique et réponses rédigées par un LLM local, évaluées
- [x] **V1.1 :** reranker, pour trouver plus souvent le bon passage
- [x] **V1.2 :** LLM plus grand, choisi par des expériences et confirmé sur un jeu de test
- [x] **V1.3 :** noms de marque reliés à leur molécule
- [x] **V1.4 :** classements de harrier et du reranker combinés
- [x] **V1.5 :** API, interface web et choix entre LLM local et API de Mistral

**Prévu ensuite :**

- [ ] Tester les pistes de [Ce qui reste à améliorer](#ce-qui-reste-à-améliorer)
- [ ] Mettre la démo en ligne

## Données

Les documents viennent de sources publiques françaises : la base de données publique des médicaments, Open Medic et l'ANSM. Leur texte n'est pas redistribué ici, à part de courts extraits cités en exemple, dans l'interface ou dans le jeu d'évaluation.
