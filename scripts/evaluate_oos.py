"""Evaluate BANKING77 and CLINC development confidence without fitting models."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from customer_support.oos import main

    main()
