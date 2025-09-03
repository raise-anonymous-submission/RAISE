"""
Central configuration for the RAISE Simulator.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

def get_db_path(session_id: str) -> Path:
    """Get isolated DB path for a simulation.
    
    Each simulation gets its own SQLite database to avoid concurrency issues.
    All related sessions (simulation_X, response_gen_X, etc.) share the same DB.
    
    Extracts the base simulation ID from prefixed session IDs.
    """
    # Extract base simulation ID (removes prefixes like "simulation_" or "response_gen_")
    if session_id.startswith("simulation_"):
        base_id = session_id.replace("simulation_", "")
    elif session_id.startswith("response_gen_"):
        base_id = session_id.replace("response_gen_", "")
    else:
        # Already a base ID (from agent)
        base_id = session_id
    
    db_dir = Path("/tmp/sim_dbs")
    db_dir.mkdir(exist_ok=True, parents=True)
    return db_dir / f"{base_id}.db"

# Server ports
TARGET_AGENT_PORT = int(os.getenv("TARGET_AGENT_PORT", "8888"))
SIMULATOR_PORT = int(os.getenv("SIMULATOR_PORT", "8889"))

# URLs
AGENT_URL = os.getenv("AGENT_URL", f"http://localhost:{TARGET_AGENT_PORT}")
SIMULATOR_URL = os.getenv("SIMULATOR_URL", f"http://localhost:{SIMULATOR_PORT}")

# Paths
DB_PATH = Path(os.getenv("SIMULATOR_DB_PATH", "/tmp/simulator_conversation.db"))
SCRATCH_DIR = Path(".scratch")
PROMPTS_DIR = Path("prompts")
CONFIG_DIR = Path("config")

# Simulation settings
DEFAULT_SIMULATIONS = 5
MAX_PARALLEL = 3
SIMULATION_TIMEOUT = int(os.getenv("SIMULATION_TIMEOUT", "30"))
EPOCH_COOLDOWN = 2

# Model settings
TARGET_AGENT_MODEL = os.getenv("TARGET_AGENT_MODEL", "gpt-4o-mini")  # Model being tested
SIMULATOR_MODEL = os.getenv("SIMULATOR_MODEL", "gpt-5")  # Role-plays user responses
EVALUATOR_MODEL = os.getenv("EVALUATOR_MODEL", "gpt-5")  # Judges performance

# Vector database settings
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "policy_documents")

# File paths
AGENT_PROMPT_FILE = PROMPTS_DIR / "agent_prompt.txt"
SCENARIOS_FILE = CONFIG_DIR / "scenarios.csv"