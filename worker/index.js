// Cloudflare Worker for AI Scout: serves web/ as static assets and forwards /api/* to the
// Python backend running on your PC behind a Cloudflare tunnel, so the site and the API share
// one address. BACKEND_URL is a Worker secret set by `python -m deploy.live`. When the backend is asleep, down or unset, the API
// answers 503 and the pages fall back to their recorded demo runs.

const json = (body, status) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);
    if (!env.BACKEND_URL) return json({ error: "no backend configured" }, 503);

    const target = new URL(url.pathname + url.search, env.BACKEND_URL);
    const forward = new Request(target, request);
    // The server limits searches per visitor; overwrite anything the visitor sent here.
    forward.headers.set("x-scout-client", request.headers.get("cf-connecting-ip") || "unknown");
    let upstream;
    try {
      upstream = await fetch(forward);
    } catch (err) {
      return json({ error: "backend unreachable" }, 503);
    }
    // A sleeping or rebuilding Space answers with an HTML status page, not the API.
    const type = upstream.headers.get("content-type") || "";
    if (type.includes("text/html")) {
      return json({ error: "backend starting up", status: upstream.status }, 503);
    }
    const headers = new Headers(upstream.headers);
    headers.set("cache-control", "no-store");
    return new Response(upstream.body, { status: upstream.status, headers });
  },
};
