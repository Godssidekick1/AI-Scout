"""
Scout Workflow (LangGraph)
==========================

    request_parser --- nothing to search ("hello", goalkeepers) ---> END with a plain reply
         |
    player_finder  <-------------+   agent: Gemini + data tools
         |                       |
     verifier  --- too few? -----+   critic: deterministic checks, loops back with feedback
         |
    +----+--------------+            fan-out: both run in the same superstep
    |                   |
 background_checker  financial_analyst
    |                   |
    +----+--------------+            join: report_writer waits for both
         |
    report_writer -> END
"""

import asyncio
import logging
import re
from typing import Optional, AsyncIterator, Dict

from langgraph.graph import END, START, StateGraph

from agents.background_checker import check_backgrounds
from agents.financial_analyst import analyze_finances
from agents.player_finder import find_players
from agents.report_writer import write_reports
from agents.request_parser import parse_request
from analysis.brief_limits import brief_notes
from agents.verifier import route_after_verify, verify_candidates
from core.context import start_context
from core.tracing import start_trace
from models.workflow_state import ScoutingState

logger = logging.getLogger(__name__)


def build_scout_workflow():
    g = StateGraph(ScoutingState)
    g.add_node("request_parser", parse_request)
    g.add_node("player_finder", find_players)
    g.add_node("verifier", verify_candidates)
    g.add_node("background_checker", check_backgrounds)
    g.add_node("financial_analyst", analyze_finances)
    g.add_node("report_writer", write_reports)

    g.add_edge(START, "request_parser")
    g.add_conditional_edges("request_parser", lambda s: END if s.get("reply") else "player_finder",
                            ["player_finder", END])
    g.add_edge("player_finder", "verifier")
    g.add_conditional_edges("verifier", route_after_verify,
                            ["player_finder", "background_checker", "financial_analyst"])
    g.add_edge(["background_checker", "financial_analyst"], "report_writer")
    g.add_edge("report_writer", END)
    return g.compile()


def _result(final: Dict, trace, ctx) -> Dict:
    reports = final.get("scouting_reports", [])
    logger.info("Workflow complete: %d reports", len(reports))
    return {
        "constraints": final.get("constraints", {}),
        "reply": final.get("reply", ""),
        "notes": brief_notes(final.get("constraints", {})) if not final.get("reply") else [],
        "club_style": final.get("club_style"),
        "reports": reports,
        "candidates_verified": len(final.get("candidates", [])),
        "rejected": final.get("rejected", []),
        "finder_attempts": final.get("finder_attempts", 0),
        "messages": final.get("messages", []),
        "errors": list(dict.fromkeys(final.get("errors", []) + ctx.errors)),
        "trace": trace.summary(),
    }


async def arun_scout(user_request: str) -> Dict:
    logger.info("Starting scout workflow: %r", user_request)
    trace = start_trace()
    ctx = start_context()
    final = await build_scout_workflow().ainvoke({"user_request": user_request}, {"recursion_limit": 40})
    return _result(final, trace, ctx)


def _step_detail(node: str, update: Dict) -> Dict:
    """The part of a node's state update worth showing live."""
    if not isinstance(update, dict):
        return {}
    if node == "request_parser":
        return {"constraints": update.get("constraints", {})}
    if node == "player_finder":
        return {"attempt": update.get("finder_attempts"),
                "proposals": [p.get("name") for p in update.get("proposals", [])]}
    if node == "verifier":
        return {"verified": [c.get("name") for c in update.get("candidates", [])],
                "rejected": update.get("rejected", [])}
    if node in ("background_checker", "financial_analyst"):
        key = "character_reports" if node == "background_checker" else "financial_assessments"
        return {"players": len(update.get(key, {}))}
    if node == "report_writer":
        return {"reports": len(update.get("scouting_reports", [])), "style": update.get("club_style")}
    return {}


OTHERS = re.compile(r"\b(?:others?|more options|different (?:names|players)|new names|alternatives|someone else|"
                    r"besides (?:these|them)|not these)\b", re.I)


def initial_state(user_request: str, previous: Optional[Dict] = None) -> Dict:
    """The graph's input. A follow-up carries the earlier brief and its shortlist: the shortlist is re-checked
    first ("only left-footed ones"), or excluded when the follow-up asks for other names."""
    state: Dict = {"user_request": user_request}
    if previous and previous.get("query"):
        state["previous_request"] = previous["query"]
        players = [p for p in previous.get("players") or [] if p.get("name")][:15]
        if OTHERS.search(user_request):
            state["rejected"] = [{"name": p["name"], "reason": "already on the earlier shortlist"} for p in players]
        else:
            state["seed_players"] = players
    return state


async def astream_scout(user_request: str, previous: Optional[Dict] = None) -> AsyncIterator[Dict]:
    """Run the graph and yield progress events as they happen, then the full result:

        {"type": "node_start", "node": ...}
        {"type": "node_end", "node": ..., "messages": [...], "detail": {...}, "errors": [...]}
        {"type": "agent_tool" | "agent_submit" | "verify", ...}   (emitted from inside nodes)
        {"type": "result", "result": <same as arun_scout>}

    This is what the web UI's live agent panel consumes (api/server.py streams it as SSE)."""
    logger.info("Streaming scout workflow: %r", user_request)
    trace = start_trace()
    ctx = start_context()
    final: Dict = {}
    graph = build_scout_workflow()
    async for mode, chunk in graph.astream(initial_state(user_request, previous), {"recursion_limit": 40},
                                           stream_mode=["tasks", "custom", "values"]):
        if mode == "values":
            final = chunk
        elif mode == "custom":
            yield chunk
        elif mode == "tasks":
            if "result" in chunk or "error" in chunk:
                update = dict(chunk.get("result") or {})
                yield {"type": "node_end", "node": chunk["name"], "messages": update.get("messages", []),
                       "errors": update.get("errors", []), "detail": _step_detail(chunk["name"], update),
                       "failed": bool(chunk.get("error"))}
            else:
                yield {"type": "node_start", "node": chunk["name"]}
    yield {"type": "result", "result": _result(final, trace, ctx)}


def run_scout(user_request: str) -> Dict:
    """Synchronous entry point for the CLI."""
    return asyncio.run(arun_scout(user_request))
