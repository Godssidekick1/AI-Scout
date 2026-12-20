"""Upload the AI Scout backend to a free Hugging Face Docker Space.

    hf auth login                                   # once; paste a token with write access
    python -m deploy.upload_space <user>/ai-scout   # creates the Space if needed, then uploads

What goes up: the Python packages the server imports, web/ (so the Space also serves the site),
requirements.txt, the Dockerfile and README from deploy/hf-space/, and the parts of .cache/ that a
search reads at run time, placed under data/ (CACHE_DIR=data in the Dockerfile). Build-only tables
such as Transfermarkt game lineups and transfers stay local.

After the first upload, add the GOOGLE_API_KEY secret in the Space's settings.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ["agents", "analysis", "api", "core", "data_sources", "forecast", "models", "web"]
FILES = ["config.py", "main.py", "requirements.txt"]
# Read during a search: the forecast model and its style index, player profiles, defensive
# rates, and the HTTP/LLM cache that holds the Understat seasons while understat.com is down.
DATA = ["forecast/service.pkl", "chroma", "transfermarkt/players.csv.gz", "transfermarkt/clubs.csv.gz",
        "defensive", "football_data", "scout_cache.db"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")


def stage(dest: Path) -> int:
    for d in CODE:
        shutil.copytree(ROOT / d, dest / d, ignore=SKIP)
    for f in FILES:
        shutil.copy2(ROOT / f, dest / f)
    for f in ("Dockerfile", "README.md"):
        shutil.copy2(ROOT / "deploy" / "hf-space" / f, dest / f)
    cache = ROOT / ".cache"
    missing = [p for p in DATA if not (cache / p).exists()]
    if missing:
        sys.exit(f"Missing from .cache: {', '.join(missing)}. Build the data first (python -m forecast.build).")
    for p in DATA:
        src, out = cache / p, dest / "data" / p
        out.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree(src, out, ignore=SKIP) if src.is_dir() else shutil.copy2(src, out))
    return sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo_id", help="<hf-username>/<space-name>, e.g. jane/ai-scout")
    ap.add_argument("--private", action="store_true", help="private Space (the Cloudflare Worker then needs a token)")
    ap.add_argument("--dry-run", action="store_true", help="stage the files and print the size, upload nothing")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="ai-scout-space-") as tmp:
        size = stage(Path(tmp))
        print(f"Staged {size / 1e6:.0f} MB in {tmp}")
        if args.dry_run:
            for p in sorted(Path(tmp).iterdir()):
                print("  ", p.name)
            return
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.repo_id, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
        api.upload_folder(repo_id=args.repo_id, repo_type="space", folder_path=tmp,
                          commit_message="Upload AI Scout backend", delete_patterns=["*"])
    owner, name = args.repo_id.split("/", 1)
    host = f"{owner}-{name}".lower().replace("_", "-").replace(".", "-")
    print(f"Uploaded. Space: https://huggingface.co/spaces/{args.repo_id}")
    print(f"API base for the Cloudflare Worker: https://{host}.hf.space")


if __name__ == "__main__":
    main()
