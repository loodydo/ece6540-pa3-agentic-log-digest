"""Which frozen design the code in this checkout is. Written into every run record.

    python scripts/design_tag.py

A design tag (design-frozen-N) marks a state of the prompts, thresholds, checks and pipeline code
after which they do not change. design_record() gives the nearest such tag that the checked-out
commit contains, that commit, and whether the pipeline folders in the working tree still equal
the tag. Outside a git checkout (an unpacked zip) it reads the file DESIGN at the repository
root, which `git archive` fills in.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIPELINE = ("digest", "proclib", "data")        # what a design tag freezes


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30,
                             stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def tag_of(describe: str) -> str:
    """'design-frozen-3-4-gabc1234' (4 commits after the tag) and 'design-frozen-3' -> 'design-frozen-3'."""
    return re.match(r"(.+?)(?:-\d+-g[0-9a-f]+)?$", describe).group(1)


def design_record() -> dict:
    """{"tag", "commit", "pipeline_equals_tag"}. tag is None when no design tag can be found."""
    top = _git("rev-parse", "--show-toplevel")
    if top and Path(top).resolve() == ROOT:                     # a git checkout of this repository
        commit = _git("rev-parse", "--short=7", "HEAD")
        tag = _git("describe", "--tags", "--match", "design-frozen*", "--abbrev=0")
        if not tag:
            return {"tag": None, "commit": commit, "pipeline_equals_tag": None}
        diff = _git("diff", "--stat", tag, "--", *PIPELINE)     # "" when the working tree equals the tag there
        return {"tag": tag, "commit": commit, "pipeline_equals_tag": diff == ""}
    stamp = ROOT / "DESIGN"                 # an unpacked archive: "<commit> <git describe>", filled in by git archive
    if stamp.exists():
        words = stamp.read_text(encoding="utf-8").split()
        if len(words) == 2 and not words[0].startswith("$"):
            return {"tag": tag_of(words[1]), "commit": words[0][:7], "pipeline_equals_tag": None, "archive": words[1]}
    return {"tag": None, "commit": None, "pipeline_equals_tag": None}


if __name__ == "__main__":
    print(json.dumps(design_record()))
    sys.exit(0)
