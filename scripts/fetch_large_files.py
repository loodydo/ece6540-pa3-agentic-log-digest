#!/usr/bin/env python3
"""Download the large files this project needs and verify them. Standard library only.

    python scripts/fetch_large_files.py              # model file and llama-server for this OS
    python scripts/fetch_large_files.py --check      # ask the hosts for sizes only; download nothing
    python scripts/fetch_large_files.py --only model # or: --only server

The files go to models/ and tools/llama-prism/ under the repository root (git ignores both).
A file that is already there with the right SHA-256 is not downloaded again, and a partial
download resumes where it stopped. Nothing is installed: the server is unpacked into tools/.

Why two files: Bonsai 2 27B (PrismML) is a 7.2 GB model file, and its PQ2_0 format needs
PrismML's build of llama.cpp. Stock llama.cpp cannot load it.
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
TOOLS = ROOT / "tools" / "llama-prism"

# name, url, size in bytes, sha256 (None = the host publishes no hash; size is checked)
MODEL = {
    "name": "Ternary-Bonsai-2-27B-PQ2_0.gguf",
    "url": "https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/"
           "Ternary-Bonsai-2-27B-PQ2_0.gguf",
    "size": 7206168928,
    "sha256": "3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1",
}

# PrismML llama.cpp release assets per platform; every asset is unpacked into tools/llama-prism/.
SERVER_RELEASE = "prism-b10743-adfffbe"
SERVER_PAGE = "https://github.com/PrismML-Eng/llama.cpp/releases"
_ASSETS = f"https://github.com/PrismML-Eng/llama.cpp/releases/download/{SERVER_RELEASE}/"
SERVER = {
    "windows-x64": [
        {"name": "llama-prism-b10743-adfffbe-bin-win-cuda-12.4-x64.zip",
         "url": _ASSETS + "llama-prism-b10743-adfffbe-bin-win-cuda-12.4-x64.zip", "size": 257322810,
         "sha256": "1b849f713bee42fda258de83770cd422e8f48dd631ce370eb0641f6458c69d87"},
        {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip",            # the CUDA runtime the server needs
         "url": _ASSETS + "cudart-llama-bin-win-cuda-12.4-x64.zip", "size": 391443627,
         "sha256": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"},
    ],
    "linux-x64": [
        {"name": "llama-prism-b10743-adfffbe-bin-linux-cuda-12.4-x64.tar.gz",
         "url": _ASSETS + "llama-prism-b10743-adfffbe-bin-linux-cuda-12.4-x64.tar.gz", "size": 268256336,
         "sha256": "fef4c7e8d83ff261d89809c1b302fe5f826adc1a74e13654b67ec056fbc1c639"},
    ],
}

BUILD_HELP = """No prebuilt llama-server is listed for this platform ({key}).
Build PrismML's llama.cpp from source (needs git, cmake, a C++ compiler and, for an NVIDIA GPU,
the CUDA toolkit):

    git clone --depth 1 --branch {tag} https://github.com/PrismML-Eng/llama.cpp tools/llama-prism-src
    cmake -S tools/llama-prism-src -B tools/llama-prism-src/build -DGGML_CUDA=ON -DLLAMA_BUILD_NUMBER={build}
    cmake --build tools/llama-prism-src/build --config Release -j --target llama-server

Then pass the binary to the run script:  python scripts/grade.py run --server-bin <path to llama-server>
Releases: {page}
"""


def platform_key() -> str:
    system = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}.get(platform.system(), platform.system().lower())
    machine = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine, machine)
    return f"{system}-{arch}"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000
    return f"{n:.1f} GB"


def verified(path: Path, item: dict) -> bool:
    if not path.exists() or path.stat().st_size != item["size"]:
        return False
    if item.get("sha256"):
        print(f"  checking SHA-256 of {path.name} ...", flush=True)
        return sha256_of(path) == item["sha256"]
    return True


def remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "fetch-large-files"})
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
        return int(n) if n else None


def download(item: dict, dest_dir: Path) -> Path:
    """Fetch one file into dest_dir, resuming a partial download, and verify it."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / item["name"]
    if verified(dest, item):
        print(f"  {item['name']}: already here and verified")
        return dest
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > item["size"]:
        part.unlink()
        have = 0
    if have < item["size"]:
        headers = {"User-Agent": "fetch-large-files"}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(item["url"], headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            if have and r.status != 206:          # host ignored the range: start again
                have = 0
            mode = "ab" if have else "wb"
            print(f"  {item['name']}: downloading {human(item['size'] - have)} from {item['url']}", flush=True)
            start, last, got = time.time(), 0.0, have
            with open(part, mode) as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    now = time.time()
                    if now - last > 5:
                        rate = (got - have) / max(now - start, 1e-6)
                        left = (item["size"] - got) / max(rate, 1)
                        print(f"    {100 * got / item['size']:5.1f}%  {human(rate)}/s  about {left / 60:.0f} min left", flush=True)
                        last = now
    if part.stat().st_size != item["size"]:
        raise SystemExit(f"  {item['name']}: got {part.stat().st_size} bytes, expected {item['size']}. "
                         "Run the script again to resume.")
    if item.get("sha256"):
        print(f"  checking SHA-256 of {item['name']} ...", flush=True)
        if sha256_of(part) != item["sha256"]:
            part.unlink()
            raise SystemExit(f"  {item['name']}: SHA-256 does not match. The partial file was removed; "
                             "run the script again.")
    part.replace(dest)
    print(f"  {item['name']}: ok")
    return dest


def unpack(archive: Path, target: Path) -> None:
    """Unpack a zip or tar archive into target, refusing entries that would land outside it."""
    target.mkdir(parents=True, exist_ok=True)
    base = target.resolve()

    def inside(name: str) -> bool:
        p = (base / name).resolve()
        return p == base or base in p.parents

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            bad = [n for n in z.namelist() if not inside(n)]
            if bad:
                raise SystemExit(f"  {archive.name}: entry outside the target folder: {bad[0]}")
            z.extractall(base)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                link_ok = True
                if m.issym():
                    link_ok = inside(str(Path(m.name).parent / m.linkname))
                elif m.islnk():
                    link_ok = inside(m.linkname)
                if not inside(m.name) or not link_ok or m.isdev():
                    raise SystemExit(f"  {archive.name}: entry outside the target folder: {m.name}")
            t.extractall(base)
    else:
        raise SystemExit(f"  {archive.name}: not a zip or tar archive")


def find_server(folder: Path) -> Path | None:
    names = ("llama-server.exe", "llama-server")
    hits = [p for n in names for p in folder.rglob(n) if p.is_file()]
    return hits[0] if hits else None


def do_model(check: bool) -> bool:
    print("Model file (Bonsai 2 27B, PrismML):")
    if check:
        return check_item(MODEL)
    download(MODEL, MODELS)
    return True


def do_server(check: bool) -> bool:
    key = platform_key()
    print(f"llama-server (PrismML llama.cpp, release {SERVER_RELEASE}) for {key}:")
    assets = SERVER.get(key)
    if not assets:
        build = SERVER_RELEASE.split("-b")[-1].split("-")[0] if "-b" in SERVER_RELEASE else "1"
        print(BUILD_HELP.format(key=key, tag=SERVER_RELEASE, build=build, page=SERVER_PAGE))
        return False
    if check:
        return all([check_item(a) for a in assets])
    have = find_server(TOOLS)
    if have:
        print(f"  already unpacked: {have}")
        return True
    for a in assets:
        archive = download(a, TOOLS / "_download")
        unpack(archive, TOOLS)
    exe = find_server(TOOLS)
    if not exe:
        raise SystemExit("  llama-server was not found in the unpacked files")
    if platform.system() != "Windows":
        exe.chmod(exe.stat().st_mode | 0o111)
    print(f"  llama-server: {exe}")
    return True


def check_item(item: dict) -> bool:
    try:
        n = remote_size(item["url"])
    except (urllib.error.URLError, OSError) as e:
        print(f"  {item['name']}: cannot reach {item['url']} ({e})")
        return False
    ok = n == item["size"]
    print(f"  {item['name']}: host reports {n} bytes, expected {item['size']}: {'ok' if ok else 'DIFFERENT'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="ask the hosts for sizes only; download nothing")
    ap.add_argument("--only", choices=["model", "server"], help="fetch only one of the two")
    a = ap.parse_args()
    free = shutil.disk_usage(ROOT).free
    if not a.check and a.only != "server" and not (MODELS / MODEL["name"]).exists() and free < MODEL["size"] * 1.05:
        raise SystemExit(f"Not enough free disk space: {human(free)} free, the model needs {human(MODEL['size'])}.")
    ok = True
    if a.only in (None, "model"):
        ok = do_model(a.check) and ok
    if a.only in (None, "server"):
        ok = do_server(a.check) and ok
    if ok and not a.check:
        print("\nAll large files are in place. Next:  python scripts/grade.py run")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
