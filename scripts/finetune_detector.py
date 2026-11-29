#!/usr/bin/env python3
"""Fine-tune a detector on one project's labels. Thin wrapper around backend/app/train.py (the same code the
app's "Train on my labels" button runs).

    backend/.venv/bin/python scripts/finetune_detector.py --project 1 --epochs 40 --name my_model [--activate]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.train import main  # noqa: E402

if __name__ == "__main__":
    main()
