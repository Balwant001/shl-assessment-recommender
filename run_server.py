"""
Start the SHL Recommender server
"""
import uvicorn
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from api.main import app

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    print(f"\n{'='*50}")
    print(f"  SHL Assessment Recommender")
    print(f"  Frontend : http://localhost:{port}")
    print(f"  API Docs : http://localhost:{port}/docs")
    print(f"  Health   : http://localhost:{port}/health")
    print(f"{'='*50}\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
