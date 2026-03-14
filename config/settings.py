import os
import pathlib
from pprint import pprint
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base project directory
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent

# ── Paths ───────────────────────────────────────────────────
RAW_DATA_PATH  = BASE_DIR / 'data' / 'raw' / 'E_Commerce_Dataset.xlsx'
PROCESSED_PATH = BASE_DIR / 'data' / 'processed' / 'customers_clean.csv'
STREAMING_DIR  = BASE_DIR / 'data' / 'streaming'

# ── SQLite Database ─────────────────────────────────────────
sqlite_env_path = os.getenv('SQLITE_PATH')
if sqlite_env_path:
    SQLITE_PATH = pathlib.Path(sqlite_env_path)
else:
    SQLITE_PATH = BASE_DIR / 'data' / 'warehouse' / 'staywise.db'

# Add validation: if SQLITE_PATH directory doesn't exist, create it automatically
SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── Streaming Config ────────────────────────────────────────
STREAM_INTERVAL = int(os.getenv('STREAM_INTERVAL_SECONDS', 300))  # 5 min
STREAM_BATCH_SIZE = int(os.getenv('STREAM_BATCH_SIZE', 10))       # 10 entries

# ── Model Paths ─────────────────────────────────────────────
MODEL_PATH       = BASE_DIR / 'models' / 'churn_model.pkl'
CLUSTER_PATH     = BASE_DIR / 'models' / 'cluster_model.pkl'
PREPROCESSOR_PATH= BASE_DIR / 'models' / 'preprocessor.pkl'

# ── ML Settings ─────────────────────────────────────────────
TARGET_COLUMN = 'Churn'
TEST_SIZE     = 0.2
RANDOM_STATE  = 42
RISK_HIGH     = 0.60
RISK_MEDIUM   = 0.30
N_CLUSTERS    = 4

# ── OpenRouter (fallback LLM) ────────────────────────────────────────────────
OPENROUTER_API_KEY  = os.getenv('OPENROUTER_API_KEY')
OPENROUTER_BASE_URL = os.getenv('OPENROUTER_BASE_URL','https://openrouter.ai/api/v1')
MODEL_NAME          = os.getenv('MODEL_NAME','mistralai/mistral-small-3.1-24b-instruct:free')
EMBED_MODEL         = os.getenv('EMBED_MODEL','sentence-transformers/all-MiniLM-L6-v2')

# ── Ollama (primary LLM — local / cloud network) ─────────────────────────────
OLLAMA_URL   = os.getenv('OLLAMA_URL',   'http://localhost:11434/api/generate')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'qwen2.5:7b-instruct-q4_k_m')

# ── Dashboard ───────────────────────────────────────────────
APP_TITLE   = 'StayWise — Churn Intelligence Platform'
PAGE_ICON   = '🔮'
REFRESH_INTERVAL_MS = STREAM_INTERVAL * 1000  # for streamlit-autorefresh

# Print all loaded settings on import for easy debugging
print("\n" + "="*50)
print("StayWise Configuration Settings Loaded:")
print("="*50)
settings_dict = {
    k: str(v) if isinstance(v, pathlib.Path) else v 
    for k, v in globals().items() 
    if k.isupper() and not k.startswith('_')
}
pprint(settings_dict)
print("="*50 + "\n")
