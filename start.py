#!/usr/bin/env python3
"""One command to run the NLP & CV Lab demo.

    python start.py

First run: creates a virtual environment in .venv and installs the
requirements (a few minutes). Every run: starts the local server and opens
the website in your browser. Press Ctrl+C in this window to stop it.

Options:
    --port 7860       port to serve on (the next free one is used if taken)
    --no-browser      don't open the browser automatically
    --skip-install    don't check/install requirements
    --no-venv         use the current Python instead of .venv
    --mock            run the site without any models (placeholder answers)
    --reinstall       force the requirements to be installed again
"""
import argparse
import hashlib
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQS = ROOT / "requirements.txt"
MIN_PY = (3, 9)

BANNER = r"""
     *   .        .   *        .      *
   .    _  _ _    ___   *  ___ __   __    .
       | \| | |  | _ \    / __|\ \ / /  *
   *   | .` | |__|  _/ _ | (__  \ V /
       |_|\_|____|_|  (_) \___|  \_/   lab   .
    .       *    .        *      .        *
"""


def say(msg):
    print(f"  * {msg}", flush=True)


def fail(msg):
    print(f"\n  ! {msg}\n", flush=True)
    sys.exit(1)


def venv_python():
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def ensure_venv():
    py = venv_python()
    if py.exists():
        return str(py)
    say("Creating a virtual environment in .venv (first run only)")
    import venv
    try:
        venv.EnvBuilder(with_pip=True).create(VENV)
    except Exception as e:  # noqa: BLE001
        fail(f"Could not create the virtual environment: {e}\n"
             "    On Debian/Ubuntu install it with:  sudo apt install python3-venv\n"
             "    Or run with --no-venv to use your current Python.")
    return str(py)


def has_nvidia():
    return shutil.which("nvidia-smi") is not None


def install(py, force=False):
    marker = (VENV if VENV.exists() else ROOT) / ".nlpcv-installed"
    gpu = has_nvidia()
    digest = hashlib.sha256(REQS.read_bytes() + f"{py}|{gpu}".encode()).hexdigest()
    if not force and marker.exists() and marker.read_text().strip() == digest:
        say("Requirements already installed")
        return
    say("Installing requirements. The first time this downloads PyTorch and takes a few minutes...")
    pip = [py, "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.run(pip + ["--upgrade", "pip"], check=False)
    # On Linux without an NVIDIA GPU, the CPU-only PyTorch wheel is ~10x smaller.
    if platform.system() == "Linux" and not gpu:
        say("No NVIDIA GPU found: installing the CPU build of PyTorch")
        r = subprocess.run(pip + ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
        if r.returncode != 0:
            say("CPU wheel install failed, falling back to the default PyTorch")
    r = subprocess.run(pip + ["-r", str(REQS)])
    if r.returncode != 0:
        fail("Installing the requirements failed (see the messages above).\n"
             "    Check your internet connection and try again, or run:\n"
             f"    {py} -m pip install -r requirements.txt")
    marker.write_text(digest)
    say("Requirements installed")


def port_free(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def pick_port(host, preferred):
    for p in range(preferred, preferred + 50):
        if port_free(host, p):
            return p
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def wait_until_up(url, proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/api/status", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    return False


def main():
    ap = argparse.ArgumentParser(description="Run the NLP & CV Lab demo website.")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--skip-install", action="store_true")
    ap.add_argument("--no-venv", action="store_true")
    ap.add_argument("--mock", action="store_true", help="placeholder answers, no model downloads")
    ap.add_argument("--reinstall", action="store_true")
    args = ap.parse_args()

    print(BANNER)
    if sys.version_info < MIN_PY:
        fail(f"Python {MIN_PY[0]}.{MIN_PY[1]} or newer is needed (this is {platform.python_version()}).")

    py = sys.executable if args.no_venv else ensure_venv()
    if not args.skip_install:
        install(py, force=args.reinstall)

    port = pick_port(args.host, args.port)
    url = f"http://{args.host if args.host != '0.0.0.0' else '127.0.0.1'}:{port}"
    env = dict(os.environ)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    env.setdefault("TRANSFORMERS_VERBOSITY", "error")
    if args.mock:
        env["NLPCV_MOCK"] = "1"
        say("Mock mode: no models will be downloaded, answers are placeholders")

    say(f"Starting the server on {url}")
    proc = subprocess.Popen([py, "-m", "uvicorn", "app.server:app", "--host", args.host, "--port", str(port),
                             "--log-level", "warning"], cwd=str(ROOT), env=env)
    try:
        if not wait_until_up(url, proc):
            if proc.poll() is None:
                proc.terminate()
            fail("The server did not start. Look at the error above; if a package is missing, "
                 "run again with --reinstall.")
        say(f"Ready! Open {url} if your browser doesn't pop up.")
        say("Models download the first time each question runs, then they're cached.")
        say("Press Ctrl+C here to stop.")
        if not args.no_browser:
            webbrowser.open(url)
        proc.wait()
    except KeyboardInterrupt:
        print()
        say("Stopping... bye!")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
