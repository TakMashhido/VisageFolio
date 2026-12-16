"""Command line entry point."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from .config import APP_NAME, VERSION, Paths


def _running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=1) as r:
            return "people_dir" in json.load(r)
    except (OSError, ValueError):
        return False


def _say(text: str) -> None:
    """Print, or show a notification when the app was started from the menu and has no terminal."""
    print(text, flush=True)
    if not sys.stdout.isatty() and sys.platform.startswith("linux") and (send := shutil.which("notify-send")):
        subprocess.run([send, "-a", APP_NAME, "-i", "visagefolio", APP_NAME, text], check=False, stderr=subprocess.DEVNULL)


def _open_when_ready(port: int) -> None:
    """The library takes a few seconds to load, and a browser that comes too early shows an error."""
    for _ in range(600):
        if _running(port):
            return _open_browser(f"http://127.0.0.1:{port}")
        time.sleep(0.3)


def _bar(message: str, fraction: float) -> None:
    print(f"\r{message:<58.58} {fraction:4.0%}", end="", flush=True)


def _tame_malloc() -> None:
    """Give big image buffers straight back to Linux; by default glibc keeps them and memory use creeps up."""
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.mallopt(-3, 1 << 20)                # M_MMAP_THRESHOLD
            libc.mallopt(-8, 4)                      # M_ARENA_MAX
        except (OSError, AttributeError):
            pass


def _open_browser(url: str) -> None:
    """Open the default browser without its own log messages landing in this terminal."""
    if sys.platform.startswith("linux") and (opener := shutil.which("xdg-open")):
        subprocess.Popen([opener, url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    else:
        webbrowser.open(url)


def serve(args: argparse.Namespace) -> int:
    url = f"http://127.0.0.1:{args.port}"
    if _running(args.port):
        print(f"{APP_NAME} is already running at {url}")
        if not args.no_browser:
            _open_browser(url)
        return 0
    import uvicorn

    from .api import create_app

    print(f"{APP_NAME} {VERSION} is starting at {url}  (Ctrl+C to quit)")
    if not args.no_browser:
        if not sys.stdout.isatty():
            _say("Starting. Your browser opens in a few seconds.")
        threading.Thread(target=_open_when_ready, args=(args.port,), daemon=True).start()
    try:
        uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning", access_log=False)
    except Exception as e:
        _say(f"Could not start. {e}")
        raise
    return 0


def stop(args: argparse.Namespace) -> int:
    """Stop the running app, unless it is in the middle of something."""
    if not _running(args.port):
        _say("It is not running.")
        return 0
    ask = urllib.request.Request(f"http://127.0.0.1:{args.port}/api/quit", method="POST", headers={"X-VisageFolio": "1"})
    try:
        urllib.request.urlopen(ask, timeout=5).close()
    except urllib.error.HTTPError as e:
        _say(json.load(e).get("detail", "Could not stop."))
        return 1
    for _ in range(60):
        if not _running(args.port):
            _say("Stopped.")
            return 0
        time.sleep(0.5)
    _say("Still stopping.")
    return 1


def setup(_: argparse.Namespace) -> int:
    from .cohort import build_cohort
    from .vision import VisionEngine
    from .weights import ensure_models

    paths = Paths().ensure()
    ensure_models(paths.models, _bar)
    engine = VisionEngine(paths.models)
    build_cohort(engine, paths, _bar)
    print(f"\nReady. Running on {'the GPU' if engine.on_gpu else 'the CPU (slow)'}.")
    return 0


def train(args: argparse.Namespace) -> int:
    """Learn from photos the user put into People/<Name>, through the open app if there is one."""
    paths = Paths().ensure()
    service = None
    if _running(args.port):
        # Two copies of the models would not fit on a small GPU, so let the running app do the work.
        base = f"http://127.0.0.1:{args.port}/api"

        def call(path: str, body: dict | None = None):
            data = None if body is None else json.dumps(body).encode()
            headers = {"X-VisageFolio": "1", "Content-Type": "application/json"}
            try:
                with urllib.request.urlopen(urllib.request.Request(base + path, data, headers), timeout=60) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                raise ValueError(json.load(e).get("detail", str(e))) from e
    else:
        from .api import Service

        service = Service(paths)
        if not service.ready:
            print("Setup is not finished. Run “uv run visagefolio setup” first.")
            return 1

    try:
        started = (call("/train", {"name": args.name}) if service is None
                   else [j.public() for j in service.start_waiting(args.name)])
        if not started:
            print(f"No new photos to learn from. Put photos in a folder with the person's name:\n"
                  f"  {paths.people / (args.name or 'Their name')}")
            return 0
        failed = 0
        for job in started:
            while True:
                jobs = call("/jobs") if service is None else service.jobs.snapshot()
                now = next((j for j in jobs if j["id"] == job["id"]), None)
                if now is None or now["state"] not in ("queued", "running"):
                    break
                _bar(f"{now['title']}: {now['message'] or 'starting'}", now["progress"])
                time.sleep(0.3)
            if now and now["state"] == "done":
                m = now["result"]
                print(f"\r{now['title'].replace('Learning', 'Learned')} from {m['photos']} photos (version {m['version']}).".ljust(70))
            else:
                failed += 1
                print(f"\r{job['title']} did not finish. {(now or {}).get('error') or ''}".ljust(70))
        return 1 if failed else 0
    except ValueError as e:
        print(e)
        return 1
    finally:
        if service:
            service.jobs.close()


def doctor(_: argparse.Namespace) -> int:
    import onnxruntime as ort
    import torch

    from .cohort import cohort_file
    from .weights import models_ready

    paths = Paths()
    print(f"{APP_NAME} {VERSION}\nData folder   {paths.home}")
    print(f"PyTorch       {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"ONNX Runtime  {ort.__version__}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU           {torch.cuda.get_device_name(0)}, {free / 2**30:.1f} of {total / 2**30:.1f} GB free")
    else:
        print("GPU           not available to PyTorch")
    ready = models_ready(paths.models) and cohort_file(paths).exists()
    print(f"Models        {'ready' if ready else 'missing: run “visagefolio setup”'}")
    if not ready:
        return 1
    from .vision import VisionEngine

    engine = VisionEngine(paths.models)
    print(f"Inference     {'every model is on the GPU' if engine.on_gpu else f'CPU fallback: {engine.providers}'}")
    return 0 if engine.on_gpu else 1


def benchmark(args: argparse.Namespace) -> int:
    from . import benchmark as bench
    from .vision import VisionEngine

    paths = Paths().ensure()
    rows = bench.run(VisionEngine(paths.models), paths, people=args.people)
    print(json.dumps(rows, indent=2)) if args.json else bench.show(rows)
    return 0


def shortcut(_: argparse.Namespace) -> int:
    """Add an app-menu entry (Linux desktops)."""
    if not sys.platform.startswith("linux"):
        print("Shortcuts are only supported on Linux.")
        return 1
    share = Path.home() / ".local/share"
    target, icon = share / "applications/visagefolio.desktop", share / "icons/hicolor/scalable/apps/visagefolio.svg"
    for p in (target, icon):
        p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).parent / "ui" / "icon.svg", icon)
    run = f'"{Path(sys.executable).parent / "visagefolio"}"'
    target.write_text(
        "[Desktop Entry]\nType=Application\nName=VisageFolio\nGenericName=AI photo organizer\n"
        "Comment=Sort photos into folders by the people in them\n"
        f"Exec={run}\nIcon=visagefolio\nTerminal=false\nStartupNotify=false\n"
        "Categories=Graphics;Photography;\nKeywords=photo;face;sort;organize;people;\nActions=stop;\n\n"
        f"[Desktop Action stop]\nName=Stop VisageFolio\nExec={run} stop\n")
    print(f"Added {target}")
    return 0


def main() -> int:
    _tame_malloc()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="visagefolio", description="Sort photos into folders by the people in them.")
    p.add_argument("--version", action="version", version=f"{APP_NAME} {VERSION}")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.set_defaults(fn=serve)
    sub = p.add_subparsers()
    sub.add_parser("setup", help="download the AI models and prepare them").set_defaults(fn=setup)
    t = sub.add_parser("train", help="learn from photos you put into People/<Name>")
    t.add_argument("name", nargs="?", help="only this person (default: everyone with new photos)")
    t.set_defaults(fn=train)
    sub.add_parser("doctor", help="check that the GPU and models work").set_defaults(fn=doctor)
    b = sub.add_parser("benchmark", help="measure sorting accuracy on a public face set")
    b.add_argument("--people", type=int, default=12)
    b.add_argument("--json", action="store_true")
    b.set_defaults(fn=benchmark)
    sub.add_parser("stop", help="stop the running app").set_defaults(fn=stop)
    sub.add_parser("shortcut", help="add VisageFolio to the app menu").set_defaults(fn=shortcut)
    args = p.parse_args()
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
