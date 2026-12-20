---
title: AI Scout
emoji: ⚽
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Football scouting agent (LangGraph + Gemini), free data
---

# AI Scout backend

The FastAPI server behind the AI Scout website: one LangGraph agent proposes players, and plain code checks them against free data (cached Understat seasons and the Transfermarkt open dataset).

- `GET /api/health`: status
- `POST /api/scout` with `{"query": "..."}`: the run, streamed as server-sent events

The public site runs on Cloudflare and forwards `/api/*` here. To run a search you need the `GOOGLE_API_KEY` secret set in this Space's settings.

This Space is uploaded by `deploy/upload_space.py` in the main repository, so edit the code there.
