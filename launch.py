"""Launch the local academic website or the Streamlit prototype."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", choices=("website", "streamlit"), nargs="?", default="website")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    if args.interface == "website":
        if not (project / "frontend/dist/index.html").is_file():
            parser.exit(1, "Build the React client with npm ci and npm run build inside frontend.\n")
        cmd = ["-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(args.port or 8000)]
    else:
        cmd = ["-m", "streamlit", "run", "streamlit_app.py", "--server.address", "127.0.0.1",
               "--server.port", str(args.port or 8501), "--server.headless", "true"]
    return subprocess.call([sys.executable, *cmd], cwd=project, env=env)

if __name__ == "__main__":
    raise SystemExit(main())
