"""Pin a sha256 per dictionary chunk. Run after any reviewed dictionary change (release step)."""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logdigest.mcp_server import load_chunks, KB_PATH
m = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in load_chunks().items()}
(KB_PATH.parent / "manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
print(f"pinned {len(m)} chunks")
