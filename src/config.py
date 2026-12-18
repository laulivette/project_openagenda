"""Configuration centrale du projet : tous les paramètres modifiables sont ici."""
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # lit le fichier .env (clé API Mistral)

# --- Chemins -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_PATH = DATA_DIR / "events_raw.json"      # réponse brute de l'API
CLEAN_PATH = DATA_DIR / "events_clean.csv"   # données nettoyées, prêtes à indexer
CLEAN_META_PATH = DATA_DIR / "events_clean.meta.json"   # date d'extraction et paramètres du CSV

# --- Source de données (Opendatasoft / OpenAgenda) ---------------------------
OPENDATASOFT_DOMAIN = "https://public.opendatasoft.com"
DATASET_ID = "evenements-publics-openagenda"

# --- Périmètre ---------------------------------------------------------------
REGION = "Île-de-France"   # valeur du champ location_region
DAYS_HISTORY = 365         # on garde les événements commençant il y a moins d'un an
                           # (et tous les événements à venir)
MAX_FUTURE_DAYS = 730      # écarte les dates aberrantes : pas d'événement à plus de 2 ans dans le futur

# --- Modèles Mistral (API) ---------------------------------------------------
MISTRAL_EMBEDDING_MODEL = "mistral-embed"     # transforme un texte en vecteur (1024 dimensions)
MISTRAL_LLM_MODEL = "mistral-small-latest"    # rédige les réponses (étape 4)

# --- Chunking ---------------------------------------------------------------
CHUNK_SIZE = 800      # taille max (en caractères) d'un morceau de DESCRIPTION
CHUNK_OVERLAP = 100   # recouvrement entre deux morceaux consécutifs

# --- Vectorisation ----------------------------------------------------------
VECTORSTORE_DIR = ROOT_DIR / "vectorstore"
EMBED_BATCH_SIZE = 32          # nombre de chunks envoyés par appel
EMBED_PAUSE_SECONDS = 1.0      # pause entre deux appels (limites de débit du plan gratuit)
TOP_K = 5                      # nombre de chunks récupérés par recherche
