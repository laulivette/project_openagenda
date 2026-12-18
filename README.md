# Puls-Events RAG : assistant de recommandation d'événements culturels

Proof of Concept (POC) d'un chatbot qui recommande des événements culturels en Île-de-France et répond à des
questions précises à partir de données réelles [OpenAgenda](https://openagenda.com), grâce à un système
**RAG** (*Retrieval-Augmented Generation*) : LangChain + Mistral + FAISS.

## Objectif

Un modèle de langage seul ne connaît pas les événements récents et peut inventer des réponses. Ici, le modèle
ne répond qu'à partir d'événements **retrouvés dans une base vectorielle** et fournis dans le prompt.

Périmètre du POC :
- **Zone** : Île-de-France.
- **Période** : événements commençant il y a moins d'un an (au moment de l'extraction) et événements à venir.
- **Données** : jeu public `evenements-publics-openagenda` (Opendatasoft).

## Architecture

```
CONSTRUCTION (une fois, rejouable à la demande)

  API OpenAgenda ──► preprocess.py ──► data/events_clean.csv (+ events_clean.meta.json)
                                              │
                          chunking.py ◄───────┘   découpe en chunks, en-tête répété
                              │
                       build_index.py ──► vectorstore/ (index FAISS + métadonnées)
                              ▲
                       providers.py : modèle d'embedding Mistral (mistral-embed)

UTILISATION (à chaque question)

  Question ──► rag_chain.py ──► recherche FAISS (top 5 événements distincts)
                    │                    │
                    │                    └─► contexte numéroté + STATUT calculé (terminé / en cours / à venir)
                    └─► prompt ──► Mistral (providers.py) ──► réponse + sources
```

## Choix techniques

| Sujet | Choix | Pourquoi |
|---|---|---|
| Embeddings | `mistral-embed` (1024 dimensions) | exigé par la mission, bon support du français |
| Modèle de réponse | `mistral-small-latest` | bon compromis qualité / coût pour un POC |
| Modèle juge (évaluation) | `mistral-large-latest` | plus fort que le modèle qui répond, pour ne pas corriger sa propre copie |
| Index | FAISS « plat » (recherche exacte), vecteurs normalisés | à quelques milliers de vecteurs, c'est le plus fiable ; classement équivalent au cosinus |
| Chunking | 800 caractères, recouvrement 100, **en-tête (titre, dates, lieu) répété dans chaque chunk** | un morceau isolé garde son contexte |
| Recherche | un seul chunk par événement | évite qu'un événement long occupe tous les résultats |
| Dates | statut calculé en Python et fourni au modèle | les modèles se trompent sur l'arithmétique de dates |
| Filtre de période | date de **début** >= date d'extraction - 365 jours | « moins d'un an » sans ambiguïté ; événements à venir conservés |

## Prérequis

- Python 3.12 (3.10 à 3.12 recommandés)
- Une clé API Mistral ([console.mistral.ai](https://console.mistral.ai)) avec une formule active (Experiment gratuite ou crédits)
- Git

## Installation

```bash
git clone <url-du-depot>
cd puls-events-rag

python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell)
# source .venv/bin/activate       # Mac / Linux

pip install -r requirements.txt   # dépendances directes
# pip install -r requirements-lock.txt   # alternative : environnement exact de développement
```

Créez le fichier `.env` à partir du modèle et renseignez votre clé :

```bash
copy .env.example .env            # Windows   (Mac / Linux : cp .env.example .env)
```

Vérification de l'installation (appelle l'API une fois) : `python check_install.py`
doit afficher `Taille du vecteur : 1024`.

## Utilisation

### 1. Reconstruire les données (pré-processing)

```bash
python -m src.explore_schema           # facultatif : affiche les champs et les régions disponibles
python -m src.preprocess               # tout le périmètre
python -m src.preprocess --limit 2000  # ou un échantillon (moins coûteux à vectoriser)
```

Produit `data/events_clean.csv` et `data/events_clean.meta.json` (date d'extraction, paramètres).
Pour un CSV déjà extrait sans cette carte d'identité : `python -m src.preprocess --init-meta AAAA-MM-JJ`.

### 2. Reconstruire la base vectorielle

```bash
python -m src.build_index --limit 50   # test rapide
python -m src.build_index              # index complet, écrase le précédent
```

Produit `vectorstore/` (index FAISS, métadonnées, `index_info.json`). Compter quelques minutes et quelques
centimes d'euro pour ~2 500 chunks (tarif public de `mistral-embed` : 0,10 $ par million de tokens).

### 3. Tester la recherche seule

```bash
python -m src.search "concert de jazz"
```

### 4. Lancer le chatbot

```bash
python -m src.chat
```

### 5. Évaluer le système

```bash
python -m src.make_eval_set            # génère un brouillon de questions annotées (à relire à la main)
python -m src.evaluate --retrieval-only   # mesure la recherche seule
python -m src.evaluate                 # recherche + réponses jugées par un LLM
```

Résultats détaillés dans `data/eval_results.csv`. `make_eval_set` refuse d'écraser un fichier déjà relu
(option `--force` pour régénérer).

## Tests

```bash
python -m pytest -q
```

Les tests n'appellent pas l'API (modèles simulés) : aucune clé n'est nécessaire. Ils couvrent :
- le nettoyage des données (région, période, doublons, valeurs manquantes) ;
- le chunking et la construction / sauvegarde / rechargement de l'index ;
- la chaîne RAG (contexte, date et statut transmis au modèle) ;
- le jeu de test annoté et le script d'évaluation ;
- **le vrai fichier de données et le vrai index** : événements de la région choisie, de moins d'un an
  par rapport à la **date d'extraction**, sans doublon, index cohérent avec les données.

Les contrôles de fraîcheur se réfèrent à la date d'extraction (`events_clean.meta.json`) et non à la date du
jour : un jeu de données est un instantané. Un avertissement non bloquant signale des données de plus de 60 jours.

**Intégration continue** : `.github/workflows/tests.yml` lance les tests à chaque `git push` (GitHub Actions).

## Structure du projet

```
puls-events-rag/
├── src/
│   ├── config.py          # tous les réglages (région, chunks, modèles, chemins)
│   ├── explore_schema.py  # exploration de l'API (champs, régions)
│   ├── preprocess.py      # téléchargement, nettoyage, carte d'identité du fichier
│   ├── chunking.py        # découpe des événements en chunks + métadonnées
│   ├── providers.py       # création des modèles Mistral (embedding, LLM)
│   ├── build_index.py     # construction / sauvegarde / chargement de l'index FAISS
│   ├── search.py          # recherche sémantique (outil de test)
│   ├── rag_chain.py       # chaîne RAG LangChain : recherche, prompt, réponse, sources
│   ├── chat.py            # chatbot en ligne de commande
│   ├── make_eval_set.py   # génération du brouillon du jeu de test annoté
│   └── evaluate.py        # évaluation (rappel de la recherche + LLM juge)
├── tests/                 # tests unitaires (pytest)
├── data/                  # events_clean.csv, events_clean.meta.json, eval_set.json, résultats d'évaluation
├── vectorstore/           # index FAISS
├── .github/workflows/     # pipeline de tests (GitHub Actions)
├── check_install.py       # vérifie l'installation et la clé API
├── requirements.txt       # dépendances directes
├── requirements-lock.txt  # environnement exact de développement (pip freeze)
├── .env.example           # modèle du fichier de configuration (clé API)
└── pytest.ini
```

## Résultats du POC

Jeu de test de 25 questions annotées (8 `date`, 8 `lieu`, 6 `ville_mois`, 3 `hors_perimetre`).

| Mesure | Run 1 | Run 2 |
|---|---|---|
| Justesse globale (LLM juge) | 0,56 (14/25) | **0,84 (21/25)** |
| `date` | 0,38 | 1,00 |
| `lieu` | 1,00 | 1,00 |
| `hors_perimetre` | 1,00 | 1,00 |
| `ville_mois` | 0,00 | 0,33 |
| Rappel de la recherche (global) | 0,886 | 0,886 |

Entre les deux runs, deux corrections : le juge connaît désormais la date du jour (une réponse « cet événement
est terminé » n'est plus pénalisée à tort), et le prompt autorise à répondre sur des périodes passées. Le rappel
de la recherche n'a pas changé : il vaut 1,00 pour les questions `date` et `lieu`, **0,58 pour `ville_mois`**.

À lire avec prudence : 25 questions seulement ; ces mêmes questions ont servi à diagnostiquer puis corriger
le système, donc 0,84 est un score optimiste ; le juge est un modèle, donc bruité.

## Limites connues et pistes pour la version finale

- **Pas de filtre sur la ville ni la période** : la recherche sémantique comprend les thèmes mais pas les dates
  ni les lieux (rappel 0,58 sur `ville_mois`). Piste : filtrer sur les métadonnées avant la recherche.
- **Séances** : on ne garde que la date de début et de fin. Un événement récurrent (ex. du 10/10 au 27/12) n'a pas
  forcément lieu un jour donné de cet intervalle. Piste : exploiter le champ `timings` de l'API.
- **Tarifs** : `conditions_fr` (gratuit, prix) n'est pas indexé, donc « un atelier gratuit » n'est pas vérifiable.
- **Échantillon** : le jeu de données du POC est un échantillon de 2 000 événements renvoyés par l'API, pas un
  tirage aléatoire (Paris y est sous-représenté).
- **Fuseaux horaires** : les dates sont en UTC ; un événement tout juste après minuit, heure de Paris, peut
  apparaître la veille.
- **Index FAISS plat** : adapté à quelques milliers de vecteurs ; au-delà de plusieurs centaines de milliers,
  passer à un index approché (IVF, HNSW).
- **Dépendance dépréciée** : `FAISS` est importé depuis `langchain-community`, en cours d'abandon. À migrer vers
  un paquet d'intégration dédié.
- **Confidentialité** : la formule gratuite Mistral peut utiliser les requêtes pour entraîner ses modèles.
  Sans importance ici (données publiques), à revoir avec des données sensibles.
- **Pas d'historique de conversation**, comme le permet l'énoncé du POC.
