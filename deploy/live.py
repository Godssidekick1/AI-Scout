"""Take the public site live from this PC: one command, Ctrl-C to stop.

    python -m deploy.live

1. starts the scout server (python -m api.server) on port 8000,
2. opens a free Cloudflare quick tunnel to it (cloudflared, no account needed),
3. points the Cloudflare Worker at the tunnel: sets its BACKEND_URL secret with wrangler,
   so https://ai-scout.<you>.workers.dev runs real searches.

While this runs, the site is live. Close it and the site falls back to the recorded demo runs.
Needs once: cloudflared (winget install --id Cloudflare.cloudflared) and `npx wrangler login`.
The server caps searches (3 per visitor per hour, 40 a day by default; see RunQuota in api/server.py).
"""
from __future__ import annotations

import argparse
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
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(1)
    return False


def set_backend(url: str) -> bool:
    npx = shutil.which("npx") or shutil.which("npx.cmd")
    if not npx:
        print("npx not found (install Node.js); set BACKEND_URL in the Cloudflare dashboard instead.")
        return False
    r = subprocess.run([npx, "--yes", "wrangler@4", "secret", "put", "BACKEND_URL", "--name", WORKER],
                       input=url, text=True, encoding="utf-8", errors="replace", capture_output=True, cwd=ROOT)
    if r.returncode != 0:
        print(r.stdout[-800:], r.stderr[-800:], sep="\n")
        print("Could not update the Worker. Run `npx wrangler login` once, then try again.")
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-worker", action="store_true", help="open the tunnel only; leave the Worker alone")
    args = ap.parse_args()

    procs = []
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
        if not wait_for(f"{url}/api/health", 60):
            print("The tunnel address is not answering yet; it can take a few seconds more.")
        if not args.no_worker and set_backend(url):
            print(f"Worker '{WORKER}' now forwards /api to the tunnel. The site is LIVE.")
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
