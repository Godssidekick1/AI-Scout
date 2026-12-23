"""Take the public site live from this PC: one command, Ctrl-C to stop.

    python -m deploy.live

1. starts the scout server (python -m api.server) on port 8000,
2. opens a free Cloudflare quick tunnel to it (cloudflared, no account needed),
3. points the Cloudflare Worker at the tunnel: sets its BACKEND_URL secret with wrangler,
   so https://ai-scout.<you>.workers.dev runs real searches,
4. checks the public address and says LIVE only once it answers. Allow a minute or two in all.

While this runs, the site is live. Close it and the site falls back to the recorded demo runs.
Needs once: cloudflared (winget install --id Cloudflare.cloudflared) and `npx wrangler login`.
The server caps searches (3 per visitor per hour, 40 a day by default; see RunQuota in api/server.py).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKER = "ai-scout"
SITE = "https://ai-scout.chopraayush2005.workers.dev"
TUNNEL_URL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def find_cloudflared() -> str:
    for p in (shutil.which("cloudflared"), r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
              r"C:\Program Files\cloudflared\cloudflared.exe"):
        if p and Path(p).exists():
            return p
    sys.exit("cloudflared not found. Install it with: winget install --id Cloudflare.cloudflared")


def wait_for(url: str, seconds: int) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            # Cloudflare refuses Python's default user agent (error 1010), so send our own
            req = urllib.request.Request(url, headers={"User-Agent": "ai-scout-launcher"})
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(1)
    return False


def wrangler_command() -> list[str] | None:
    """The wrangler npx already downloaded, run directly: npx spends about 30s before starting it.
    Falls back to npx, which downloads it the first time."""
    node = shutil.which("node")
    cache = Path(os.environ.get("LOCALAPPDATA", "")) / "npm-cache" / "_npx"
    found = sorted(cache.glob("*/node_modules/wrangler/bin/wrangler.js"), key=lambda p: p.stat().st_mtime)
    if node and found:
        return [node, str(found[-1])]
    npx = shutil.which("npx") or shutil.which("npx.cmd")
    return [npx, "--yes", "wrangler@4"] if npx else None


def set_backend(url: str) -> bool:
    wrangler = wrangler_command()
    if not wrangler:
        print("npx not found (install Node.js); set BACKEND_URL in the Cloudflare dashboard instead.")
        return False
    try:
        r = subprocess.run([*wrangler, "secret", "put", "BACKEND_URL", "--name", WORKER],
                           input=url, text=True, encoding="utf-8", errors="replace", capture_output=True, cwd=ROOT,
                           timeout=240)
    except subprocess.TimeoutExpired:
        print("Cloudflare did not take the new address within 4 minutes. Check your connection, then try again.")
        return False
    if r.returncode != 0:
        print(r.stdout[-800:], r.stderr[-800:], sep="\n")
        print("Could not update the Worker. Run `npx wrangler login` once, then try again.")
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--site", default=SITE, help="the public address to check")
    ap.add_argument("--no-worker", action="store_true", help="open the tunnel only; leave the Worker alone")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    procs, started = [], time.time()
    try:
        server = subprocess.Popen([sys.executable, "-m", "api.server", "--port", str(args.port)], cwd=ROOT)
        procs.append(server)
        print(f"Starting the scout server on port {args.port}...")
        if not wait_for(f"http://127.0.0.1:{args.port}/api/health", 120):
            sys.exit("The server did not start; see the messages above.")

        tunnel = subprocess.Popen([find_cloudflared(), "tunnel", "--no-autoupdate", "--url", f"http://localhost:{args.port}"],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace", cwd=ROOT)
        procs.append(tunnel)
        print("Opening a Cloudflare tunnel...")
        url = None
        for line in tunnel.stdout:
            m = TUNNEL_URL.search(line)
            if m:
                url = m.group(0)
                break
        if not url:
            sys.exit("cloudflared exited without a tunnel address.")
        threading.Thread(target=lambda: [None for _ in tunnel.stdout], daemon=True).start()  # keep its pipe drained

        print(f"Tunnel: {url}")
        # Don't wait for this PC to resolve the new tunnel first: only Cloudflare has to reach it, and
        # that wait could hold the site back a full minute. The public address is the check that counts.
        if not args.no_worker:
            print("Telling Cloudflare to use this tunnel (up to a minute or two; the site is NOT live yet)...")
            if set_backend(url):
                print("Checking the public site...")
                if wait_for(f"{args.site}/api/health", 90):
                    print(f"LIVE after {time.time() - started:.0f}s: {args.site}")
                else:
                    print(f"NOT LIVE: {args.site} can't reach this PC yet. Give it a minute and reload; "
                          "if it still shows the demo, press Ctrl-C and run this again.")
        print("Press Ctrl-C to stop (the site falls back to the demo).")
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        print("A process stopped; shutting down.")
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
