"""Web API: the streamed run carries every step, the agent's tool calls and the final result."""

import json

from fastapi.testclient import TestClient

from api.server import app
from tests.conftest import REAL_WINGERS, WINGER_QUERY, last_human, submit, tool_call


def parse_sse(body: str):
    events = []
    for block in body.strip().split("\n\n"):
        data = [line[6:] for line in block.splitlines() if line.startswith("data: ")]
        if data:
            events.append(json.loads("".join(data)))
    return events


def scripted_agent(messages, turn):
    if "Call submit_candidates" in last_human(messages) or turn > 1:
        return submit(REAL_WINGERS)
    return tool_call("search_league_players", {"league": "premier_league", "position": "winger"})


def test_stream_has_steps_agent_events_and_result(fake_gemini):
    fake_gemini(scripted_agent)
    with TestClient(app) as client:
        r = client.post("/api/scout", json={"query": WINGER_QUERY})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start" and kinds[-1] == "result"

    started = [e["node"] for e in events if e["type"] == "node_start"]
    ended = [e["node"] for e in events if e["type"] == "node_end"]
    for node in ("request_parser", "player_finder", "verifier", "background_checker",
                 "financial_analyst", "report_writer"):
        assert node in started and node in ended
    assert started.index("request_parser") < started.index("player_finder") < started.index("report_writer")

    tools = [e for e in events if e["type"] == "agent_tool"]
    assert tools and tools[0]["tool"] == "search_league_players"
    assert any(e["type"] == "agent_submit" for e in events)
    assert any(e["type"] == "verify" and e["ok"] for e in events)

    finder_end = next(e for e in events if e["type"] == "node_end" and e["node"] == "player_finder")
    assert set(finder_end["detail"]["proposals"]) == set(REAL_WINGERS)

    result = events[-1]["result"]
    assert result["reports"] and all("positions" in rep and "why_recommended" in rep for rep in result["reports"])


def test_rejects_empty_query():
    with TestClient(app) as client:
        assert client.post("/api/scout", json={"query": ""}).status_code == 422


def test_health_and_pages():
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert {"gemini", "news", "forecast_model", "busy"} <= set(h)
        assert client.get("/").status_code == 200
        nope = client.get("/api/nope")
        assert nope.status_code == 404 and nope.headers["content-type"].startswith("application/json")
        assert client.get("/nope").headers["content-type"].startswith("text/html")


def test_run_quota_limits_each_visitor_and_the_day():
    from api.server import RunQuota
    q = RunQuota(per_ip_hour=2, per_day=3)
    t = 1_800_000_000.0
    assert q.refuse("a", t) == "" and q.refuse("a", t + 1) == ""
    assert "this hour" in q.refuse("a", t + 2)            # third from the same visitor within the hour
    assert q.refuse("b", t + 3) == ""                      # another visitor still gets one
    assert "Today's" in q.refuse("c", t + 4)               # day cap of 3 reached
    assert q.refuse("a", t + 86_400) == ""                 # next day, an hour later: allowed again
    assert RunQuota(0, 0).refuse("a", t) == ""             # 0 = no cap


def test_quiet_stream_sends_keepalives(monkeypatch):
    # Cloudflare cut a live run that went ~2 minutes without an event (the verifier is quiet while it checks).
    import asyncio as aio
    from fastapi.testclient import TestClient
    import api.server as server
    import agents.scout_workflow as wf

    async def slow(query, previous=None):
        await aio.sleep(0.35)
        yield {"type": "result", "result": {"reports": []}}

    monkeypatch.setattr(wf, "astream_scout", slow)
    monkeypatch.setattr(server, "KEEPALIVE", 0.1)
    monkeypatch.setattr(server, "quota", server.RunQuota(0, 0))
    with TestClient(server.app) as client:
        body = client.post("/api/scout", json={"query": "a quick winger"}).text
    assert body.count(": keep-alive") >= 2
    assert body.index("event: start") < body.index(": keep-alive") < body.index("event: result")


def test_result_survives_a_dropped_stream(monkeypatch):
    # The quick tunnel reset a live run's connection at 1m11s; the page now fetches the result by run id.
    import json as js
    from fastapi.testclient import TestClient
    import api.server as server
    import agents.scout_workflow as wf

    async def quick(query, previous=None):
        yield {"type": "result", "result": {"reports": [{"player_name": "Saka"}]}}

    monkeypatch.setattr(wf, "astream_scout", quick)
    monkeypatch.setattr(server, "quota", server.RunQuota(0, 0))
    with TestClient(server.app) as client:
        body = client.post("/api/scout", json={"query": "a quick winger"}).text
        start = js.loads(body.split("data: ", 1)[1].split("\n", 1)[0])
        got = client.get(f"/api/scout/{start['run_id']}").json()
        assert got["status"] == "done" and got["event"]["result"]["reports"][0]["player_name"] == "Saka"
        assert client.get("/api/scout/nope").status_code == 404
        assert not server._run_lock.locked()          # the lock is free for the next search
