"""Set up and run Nét Studio from a checkout, using only the standard library."""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import webbrowser


ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
WEB = ROOT / "web"


def torch_channel() -> str:
    """Select a published wheel series within the driver's CUDA ceiling."""
    try:
        report = subprocess.check_output(
            ["nvidia-smi"], timeout=5, stderr=subprocess.DEVNULL, text=True, errors="replace"
        )
    except (OSError, subprocess.SubprocessError):
        return "cpu"
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", report)
    if match:
        ceiling = tuple(map(int, match.groups()))
        for major, minor in ((12, 8), (12, 6), (12, 4), (11, 8)):
            if ceiling >= (major, minor):
                return f"cu{major}{minor}"
    return "cpu"


def install_python(refresh: bool, cpu: bool) -> None:
    ready = ENV / ".studio-ready"
    if ready.is_file() and PYTHON.is_file() and not refresh:
        return

    ready.unlink(missing_ok=True)
    if not PYTHON.is_file():
        subprocess.run([sys.executable, "-m", "venv", ENV], check=True)

    pip = [PYTHON, "-m", "pip", "install"]
    # Pin an existing pair so pip cannot silently replace an accelerator build.
    probe = """
from importlib.metadata import version, PackageNotFoundError
for name in ('torch', 'torchvision'):
    try:
        print(name + '==' + version(name))
    except PackageNotFoundError:
        pass
"""
    pins = subprocess.check_output([PYTHON, "-c", probe], text=True).splitlines()
    if len(pins) == 1:
        raise SystemExit("Install a matching torch and torchvision pair in .venv. See docs/install.md.")
    if not pins and sys.platform != "darwin":
        channel = "cpu" if cpu else torch_channel()
        print(f"Installing PyTorch ({channel})", flush=True)
        subprocess.run(
            [*pip, "torch", "torchvision", "--index-url", f"https://download.pytorch.org/whl/{channel}"],
            check=True,
        )
        pins = subprocess.check_output([PYTHON, "-c", probe], text=True).splitlines()
    if refresh:
        pip.append("--upgrade")
    subprocess.run([*pip, "-r", ROOT / "requirements.txt", *pins], check=True)
    ready.touch()


def build_ui(force: bool) -> None:
    index = WEB / "dist" / "index.html"
    ready = WEB / "dist" / ".studio-ready"
    if not force and ready.is_file() and index.is_file():
        return
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise SystemExit("Install Node.js LTS with npm to build the UI. See docs/install.md.")
    ready.unlink(missing_ok=True)
    subprocess.run([npm, "ci", "--include=dev"], cwd=WEB, check=True)
    subprocess.run([npm, "run", "build"], cwd=WEB, check=True)
    if not index.is_file():
        raise SystemExit("Build failed: web/dist/index.html is missing.")
    ready.touch()


def open_when_ready(process: subprocess.Popen, host: str, port: int, url: str) -> None:
    deadline = time.monotonic() + 120
    while process.poll() is None and time.monotonic() < deadline:
        connection = http.client.HTTPConnection(host, port, timeout=5)
        try:
            connection.request("GET", "/api/health")
            response = connection.getresponse()
            if response.status == 200 and json.load(response).get("ok") is True:
                if process.poll() is None:
                    webbrowser.open(url)
                return
        except (OSError, http.client.HTTPException, ValueError):
            pass
        finally:
            connection.close()
        time.sleep(0.5)
    if process.poll() is None:
        print(f"Still starting. Open {url} manually when ready.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="skip NVIDIA detection for a fresh install")
    parser.add_argument("--refresh", action="store_true", help="update dependencies and rebuild the UI")
    parser.add_argument("--build-only", action="store_true", help="prepare Python and rebuild UI without starting")
    parser.add_argument("--no-browser", action="store_true", help="skip opening the browser")
    args = parser.parse_args()
    install_python(args.refresh, args.cpu)
    build_ui(args.refresh or args.build_only)
    if args.build_only:
        return 0

    env = os.environ.copy()
    host = env.setdefault("NET_HOST", "127.0.0.1")
    port = int(env.setdefault("NET_PORT", "8787"))
    local = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    address = f"[{local}]" if ":" in local else local
    url = f"http://{address}:{port}/"
    print(f"Starting Studio at {url} (Ctrl+C to stop)", flush=True)
    with subprocess.Popen([PYTHON, "-m", "net"], cwd=ROOT, env=env) as process:
        if not args.no_browser:
            open_when_ready(process, local, port, url)
        return process.wait()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        sys.exit(f"Studio: {exc}. See docs/install.md.")
