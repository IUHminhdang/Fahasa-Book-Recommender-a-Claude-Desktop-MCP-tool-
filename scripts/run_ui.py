"""Launch the Gradio book search UI.

Run from the project root (fhs_book_recommender):

    ..\\.venv\\Scripts\\python.exe scripts\\run_ui.py

Or:

    ..\\.venv\\Scripts\\python.exe -m app.ui.gradio_app
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ui.gradio_app import launch

if __name__ == "__main__":
    launch()
