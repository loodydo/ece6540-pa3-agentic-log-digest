"""Put one evalkit run and its traces into results/evaluation/<name>/.

    python scripts/collect_evaluation.py eval/runs/<timestamp> eval/traces_pa3/<dir> <name> "<command line>"

Copies the run folder as it is (results.md, results.csv, cases/, manifest.json) and the stage
traces (traces/<window stem>.jsonl), and writes report.txt (scripts/pa3_eval_report.py). Two
things are changed in the copy, and only these: in manifest.json the two absolute paths become
paths relative to the repository root, and a "command_line" entry says how the run was started.
Nothing in the results is touched.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def relative(path: str) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 4:
        print(__doc__)
        return 2
    run, traces, name, command = Path(argv[0]), Path(argv[1]), argv[2], argv[3]
    dest = ROOT / "results" / "evaluation" / name
    if dest.exists():
        print(f"{dest} exists already; not overwriting it")
        return 1
    shutil.copytree(run, dest)
    shutil.copytree(traces, dest / "traces")
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    manifest["config_file"] = relative(manifest["config_file"])
    manifest["cases_file"] = relative(manifest["cases_file"])
    manifest["command_line"] = command
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    report = subprocess.run([sys.executable, str(ROOT / "scripts" / "pa3_eval_report.py"), str(dest),
                             "--traces", str(dest / "traces")], capture_output=True, text=True, encoding="utf-8").stdout
    (dest / "report.txt").write_text(report, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(f"collected {run} -> {dest.relative_to(ROOT).as_posix()} ({len(list((dest / 'cases').glob('*.json')))} cases, "
          f"{len(list((dest / 'traces').glob('*.jsonl')))} traces)")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
