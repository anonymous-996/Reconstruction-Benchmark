"""Uvicorn entry point for the web server."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

SRC_DIR = Path(__file__).resolve().parents[2]


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Start AI Professor web server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run(
        "ai_professor.web.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        # Only watch application source. Avoid restarting when runs write to logs/.
        reload_dirs=[str(SRC_DIR)] if args.reload else None,
        reload_excludes=["*.pyc", "*.pyo", "__pycache__"] if args.reload else None,
    )


if __name__ == "__main__":
    main()
