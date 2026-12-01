"""Start the procedure-library server as a child process on a free local port, and stop it.

    with spawn("--answer-every 3") as tools:
        ... tools.url ...

Used by the command line and the runners (--tools-spawn "FLAGS"), so one command is enough to
run the stand-in pipeline with a real tool server.
"""
from __future__ import annotations

import atexit
import json
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def split_flags(flags: str) -> list:
    """Split a flags string; a value with spaces or backslashes can be put in double quotes."""
    parts = shlex.split(flags, posix=False)
    return [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]


class SpawnedServer:
    def __init__(self, flags: str = "", wait_s: float = 30.0):
        cmd = [sys.executable, "-m", "proclib.server", "--port", "0", *split_flags(flags)]
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     stdin=subprocess.DEVNULL)
        line = self.proc.stdout.readline()               # the server's one start-up line names its URL
        m = re.search(r"(http://\S+/mcp)", line)
        if not m:
            rest = line + (self.proc.stdout.read() if self.proc.poll() is not None else "")
            self.stop()
            raise RuntimeError(f"procedure-library server did not start: {rest.strip()[:400]}")
        self.url, self.banner = m.group(1), line.strip()
        atexit.register(self.stop)
        t0 = time.monotonic()
        while not self._answers():
            if self.proc.poll() is not None or time.monotonic() - t0 > wait_s:
                self.stop()
                raise RuntimeError("procedure-library server started but does not answer")
            time.sleep(0.1)

    def _answers(self) -> bool:
        body = json.dumps({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                return "result" in json.loads(r.read())
        except Exception:  # noqa: BLE001
            return False

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.proc.stdout and not self.proc.stdout.closed:
            self.proc.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


def spawn(flags: str = "") -> SpawnedServer:
    return SpawnedServer(flags)
