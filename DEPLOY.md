# Putting AI Scout online with Cloudflare (free)

The site has two halves, and they go online in different ways:

| Part | What it is | Where it can run for free |
|---|---|---|
| `web/` | Plain HTML, CSS and JS, plus three recorded runs in `web/demo/` | **Cloudflare Pages.** It is a static site with no build step. |
| `api/` + agents | Python: FastAPI, LangGraph, pandas, ChromaDB, the forecast model, Gemini calls; one search takes 1.5–5 minutes | **Your own PC**, reached through a **Cloudflare Tunnel**. Cloudflare's own servers can't run it for free (see the end). |

The pages ask `/api/health` when they load. If nothing answers, they switch to **Demo** and replay the recorded runs, so the Pages site works with no server at all. This was checked by serving `web/` on its own: the scout replay, cards, reports, shortlist and how page all work, and the only error is the expected 404 from `/api/health`.

---

## Part 1: the demo site on Cloudflare Pages

You get a permanent `https://<name>.pages.dev` address that redeploys whenever you push.

### Option A: connect the GitHub repo (recommended)

1. Sign in at <https://dash.cloudflare.com> (a free account is enough).
2. Go to **Workers & Pages → Create → Pages → Connect to Git**. If the screen only offers Workers, look for the "Pages" or "Looking to deploy Pages?" link.
3. Authorise GitHub and pick **Godssidekick1/AI-Scout**.
4. Build settings:
   - Production branch: `main`
   - Framework preset: **None**
   - Build command: *(leave empty)*
   - Build output directory: `web`
5. Click **Save and Deploy**. The first deploy takes under a minute.

After that, every push to `main` updates the live site. A push to any other branch (such as `build`) gets its own preview URL, so you can check changes before merging.

Only the `web/` folder is published. Your Python code, `.env` and caches stay private.

### Option B: deploy from your PC with Wrangler (no Git link)

Node is already installed, so this works without installing anything else:

```powershell
npx wrangler login
```

```powershell
npx wrangler pages deploy web --project-name ai-scout --branch main
```

The first command opens a browser so you can sign in to Cloudflare. The second uploads `web/` and prints the URL. Run the second one again whenever you want to update the site.

---

## Part 2: live searches through a Cloudflare Tunnel

A tunnel gives your local server a public HTTPS address. Visitors get the full site with real searches running on your PC and your Gemini key. Nothing gets opened in your router.

1. Install cloudflared (one time):

   ```powershell
   winget install --id Cloudflare.cloudflared
   ```

2. Start the server as usual:

   ```powershell
   python -m api.server
   ```

3. In a second terminal, open a quick tunnel (it needs no account):

   ```powershell
   cloudflared tunnel --url http://localhost:8000
   ```

   It prints an address like `https://something-random.trycloudflare.com`. That address serves the whole site in **Live** mode.

Things to know:

- The address only works while your PC, the server and cloudflared are all running, and it changes every time you start cloudflared.
- Anyone with the link spends **your** Gemini free-tier quota. The server runs one search at a time and tells a second visitor to wait (HTTP 429), so the worst case is a queue, not a bill. Still, share the link only with people you choose.
- A permanent address such as `scout.yourdomain.com` needs a **named tunnel** and a domain on Cloudflare. The tunnel is free but the domain isn't (around $10 a year), so this guide stops at quick tunnels.

---

## Why the backend can't run on Cloudflare itself for free

- **Workers (free):** Python Workers can't load this stack (pandas with pyarrow, ChromaDB, lxml, the saved forecast model and the Transfermarkt files on disk). They also cap CPU time per request far below a 1.5–5 minute agent run.
- **Cloudflare Containers** could run it, but they need the paid Workers plan.

So the free setup is: **Pages for the always-on demo, and a tunnel when you want to show it live.**

A possible next step is to have the Pages site call a tunnel URL when one is running. That needs a small change: an API base URL setting in `web/assets/common.js` and CORS on the server.
