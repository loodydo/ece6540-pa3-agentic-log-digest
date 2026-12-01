"""evalkit entry point: run one held-out window through the log-digest pipeline.

Puts the repository root on the import path, so the command in eval*.json works from this
folder on Linux, macOS and Windows. Arguments are those of `python -m digest.cli`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from digest.cli import main  # noqa: E402

sys.exit(main())
