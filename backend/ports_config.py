import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables from the .env file in the root directory
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

# Configuration for your backend instances
BACKEND_INSTANCES = [
    {
        "port": 8001,
        "api_key": os.getenv("LLM_KEY_8001", os.getenv("OLLAMA_API_KEY")),
        "name": "Node-1"
    },
    {
        "port": 8002,
        "api_key": os.getenv("LLM_KEY_8002", os.getenv("OLLAMA_API_KEY")),
        "name": "Node-2"
    },
    {
        "port": 8003,
        "api_key": os.getenv("LLM_KEY_8003", os.getenv("OLLAMA_API_KEY")),
        "name": "Node-3"
    }
]

# The main port your frontend will connect to
GATEWAY_PORT = 8000
GATEWAY_HOST = "127.0.0.1"
