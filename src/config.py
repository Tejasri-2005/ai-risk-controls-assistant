"""Central settings. Change values here, not inside other files."""
import os
from dotenv import load_dotenv

load_dotenv()

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Retrieval
TOP_K = 4
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = "chroma_db"

# LLM
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")

# Guardrails
MIN_CONFIDENCE = 0.30      # below this, the app refuses to answer
HIGH_CONFIDENCE = 0.55     # at or above this, confidence is labelled "high"
MAX_QUESTION_LEN = 500

# Audit log
DB_PATH = "db/audit_log.db"
