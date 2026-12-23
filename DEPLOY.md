# Putting AI Scout online with Cloudflare (free)

The live site is the Cloudflare Worker **ai-scout** (`https://ai-scout.chopraayush2005.workers.dev`). Cloudflare deploys it from GitHub on every push to `main`, using [`wrangler.jsonc`](wrangler.jsonc).

| Part | What it is | Where it runs |
|---|---|---|
| `web/` | The pages, plus three recorded runs in `web/demo/` | Cloudflare, as the Worker's static assets. Always on. |
| [`worker/index.js`](worker/index.js) | Forwards `/api/*` to the Python backend at the `BACKEND_URL` secret | Cloudflare, as part of the same Worker |
| `api/` + agents | Python: FastAPI, LangGraph, pandas, ChromaDB, the forecast model, Gemini calls; a search takes 1.5–5 minutes | **Your PC**, reached through a free Cloudflare quick tunnel |

- **While your PC runs `python -m deploy.live`,** the site is **Live** and runs real searches.
- **The rest of the time,** `/api/*` answers 503. The pages then switch to **Demo**, and every reply says plainly that it is a recording of another brief.

---

## Going live (each time)

```powershell
python -m deploy.live
```

It:
1. starts the scout server on port 8000,
2. opens a quick tunnel with `cloudflared` (this needs no Cloudflare account, and the address is new each time),
3. sets the Worker's `BACKEND_URL` secret to that address with `wrangler`,
4. checks the public address and prints `LIVE after …s` once it answers. Until that line appears the site still shows the demo; allow a minute or two.

Press **Ctrl-C** to stop, and the site falls back to the demo. The tunnel only exposes the scout server, not the rest of your PC.

### One-time setup

```powershell
winget install --id Cloudflare.cloudflared --exact
```

```powershell
npx wrangler login
```

The second command opens Cloudflare in your browser so you can let wrangler update your Worker. `deploy.live` needs this to set the secret.

---

## Limits on what visitors can do

The server is built to be safe to expose:

- **One search at a time.** A second visitor gets "a run is already in progress" (HTTP 429) straight away, so your PC never runs more than one search.
- **3 searches per visitor per hour and 40 a day in total.** The Worker passes on each visitor's address. Change the limits with the environment variables `SCOUT_RUNS_PER_IP_HOUR` and `SCOUT_RUNS_PER_DAY` (0 means no cap).
- **Briefs are capped at 600 characters.**

The worst case is your Gemini free-tier quota running out for the day. It costs money only if billing is enabled on the Google Cloud project behind your API key, so check that in Google AI Studio.

---

## Why not a free host in the cloud?

- **Hugging Face Spaces:** Docker Spaces now need a PRO subscription even on the free CPU. Only static Spaces are free. (Tried on 2026-12-20; the upload script `deploy/upload_space.py` is kept in case that changes.)
- **Cloudflare Workers (free):** Python Workers can't load this stack (pandas with pyarrow, ChromaDB, lxml, the saved model and the data files), and they cap CPU time far below a multi-minute agent run. **Cloudflare Containers** could run it, but they need the paid plan.
- **A permanent tunnel address** (such as `scout.yourdomain.com`) needs a named tunnel and your own domain on Cloudflare. The domain costs about $10 a year, so the free setup uses quick tunnels and updates the Worker each time.
