"""The raw log with Hindsight as the store: the study's raw-log set-ups, the local SQLite search swapped for
Hindsight's sessions API (Hindsight Cloud dev). Nothing is kept locally.

Write: every past conversation is appended to a Hindsight session (`POST .../sessions/{id}`). The bank is set
to `retain_extraction_mode=chunks` with observations and consolidation off, so no LLM runs on the server.
Read: the agent's tools call `GET .../sessions/search` (BM25 text search, no embeddings), `.../sessions/{id}/turns`
and `.../sessions`. Nothing is injected: the agent searches when it decides to, as with the raw log.

The SQL tools of the raw log (`log_query`, `log_describe`, `sessions_query`) have no Hindsight counterpart and
are dropped; a read tool takes the place of the SQL reads that fetched whole messages.

  --kind log       DolphinBench (log.ts): log_search, log_read
  --kind sessions  CL-Bench (sessions.ts): sessions_list, sessions_search, sessions_read
  --kind hermes    TriageBench: session_search, shaped like Hermes' own (search / read / browse)

Env: HS_URL, HS_KEY, HS_BANK.

  python hs_sessions_mcp.py seed-dolphin --life-sim .../morgan/life_sim.yaml --bank amb-hslog-morgan  # one session
  python hs_sessions_mcp.py serve --kind log          # stdio MCP server
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# what makes the bank a plain log: chunks stored as sent, no LLM extraction, no observations
BANK_CONFIG = {"retain_extraction_mode": "chunks", "enable_observations": False, "enable_auto_consolidation": False}


class HS:
    def __init__(self, url: str = "", key: str = "", bank: str = "") -> None:
        self.url = (url or os.environ["HS_URL"]).rstrip("/")
        self.key = key or os.environ.get("HS_KEY", "")
        self.bank = bank or os.environ.get("HS_BANK", "")

    def call(self, method: str, path: str, body: dict | None = None, params: dict | None = None) -> dict:
        q = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None}, doseq=True)
        url = f"{self.url}/v1/default/banks/{urllib.parse.quote(self.bank, safe='')}{path}" + (f"?{q}" if q else "")
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
        for attempt in range(8):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data, headers, method=method), timeout=60) as r:
                    return json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                if e.code in (429, 502, 503, 504) and attempt < 7:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Hindsight {e.code}: {e.read().decode(errors='replace')[:300]}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == 7:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError

    def setup_bank(self) -> None:
        self.call("PUT", "", {})
        self.call("PATCH", "/config", {"updates": BANK_CONFIG})

    def append(self, session_id: str, messages: list[dict]) -> None:
        """Append messages ({"id", "role", "content", "timestamp"?, ...}) in pages, then end the turn."""
        for i in range(0, len(messages), 400):
            last = i + 400 >= len(messages)
            self.call("POST", f"/sessions/{urllib.parse.quote(session_id, safe='')}",
                      {"messages": messages[i:i + 400], "turn_end": last, "session": {"document": True}})

    def search(self, query: str, limit: int, **f) -> dict:
        return self.call("GET", "/sessions/search", params={"q": query, "limit": limit, **f})

    def turns(self, session_id: str, from_seq: int = 1, to_seq: int | None = None, limit: int = 100) -> dict:
        return self.call("GET", f"/sessions/{urllib.parse.quote(session_id, safe='')}/turns",
                         params={"from_seq": max(1, from_seq), "to_seq": to_seq, "limit": limit})

    def sessions(self, limit: int = 500, offset: int = 0) -> dict:
        return self.call("GET", "/sessions", params={"limit": limit, "offset": offset})


def _text(turn: dict) -> str:
    c = turn.get("content")
    return c if isinstance(c, str) else json.dumps(c) if c else ""


# ---------------------------------------------------------------- DolphinBench (log.ts, as log_mcp.py --kind log)
# log.ts is one thread event log of the user's messages: here one Hindsight session ("thread"), one user turn per
# message, seq = log.ts seq. Each turn starts with its date, as log.ts indexes "{date} {content}": two personas'
# stories run past the server's clock, and Hindsight stamps a turn dated in the future at the server's own time,
# so the turn's own time cannot carry the date.
THREAD = "thread"
L_POLICY = {"maxResults": 30, "maxReadMessages": 60, "maxRecordChars": 32768}
L_SEARCH = ("Search the user's full message history for messages matching the words of query (BM25 full-text "
            "ranking; plain words, no operators). Hits are best first, each with its seq (message number, in order) "
            "and a snippet of the words around the match. Each message starts with its date. Use log_read with "
            "fromSeq/toSeq to read complete messages. more reports additional matches.")
L_READ = ("Read complete messages from the user's message history, in order, from fromSeq through toSeq (message "
          "numbers as search hits report them). Each message starts with its date.")
_NN, _POS = {"type": ["integer", "null"], "minimum": 0}, {"type": ["integer", "null"], "minimum": 1}
L_TOOLS = {
    "log_search": (L_SEARCH, {"query": {"type": "string", "minLength": 1}, "limit": _POS}, ["query"]),
    "log_read": (L_READ, {"fromSeq": {"type": "integer", "minimum": 1}, "toSeq": _POS}, ["fromSeq"]),
}


def seed_dolphin(life_sim: str, bank: str) -> None:
    from datetime import datetime
    import yaml
    sim = yaml.load(open(life_sim, encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    hs = HS(bank=bank)
    hs.setup_bank()
    now, msgs = time.time(), []
    for s in sim["sessions"]:
        date = str(s.get("narrative_date", ""))
        for text in s.get("messages", []):
            msg = {"id": f"m{len(msgs) + 1}", "role": "user", "content": f"{date} {text}"}
            try:  # the turn's own time too, when the server keeps it (a past date)
                if datetime.fromisoformat(date).timestamp() < now:
                    msg["timestamp"] = date
            except ValueError:
                pass
            msgs.append(msg)
    hs.append(THREAD, msgs)
    print(f"{len(msgs)} messages -> bank {bank}")


class Log:
    def __init__(self) -> None:
        self.hs = HS()

    def log_search(self, a: dict) -> dict:
        n = min(a.get("limit") or L_POLICY["maxResults"], L_POLICY["maxResults"])
        r = self.hs.search(a["query"], n)
        return {"hits": [{"seq": h["seq"], "score": h["score"], "snippet": h["snippet"]} for h in r["hits"]],
                "more": r["more"], "policy": L_POLICY}

    def log_read(self, a: dict) -> dict:
        lo = int(a["fromSeq"])
        hi = min(int(a.get("toSeq") or lo), lo + L_POLICY["maxReadMessages"] - 1)
        r = self.hs.turns(THREAD, lo, hi, hi - lo + 1)
        return {"messages": [{"seq": t["seq"], "content": _text(t)[:L_POLICY["maxRecordChars"]]} for t in r["items"]],
                "more": r["more"] or hi < int(a.get("toSeq") or lo), "policy": L_POLICY}


# ---------------------------------------------------------------- CL-Bench (sessions.ts, as log_mcp.py --kind sessions)
S_POLICY = {"maxListResults": 50, "maxSearchResults": 25, "maxReadTurns": 60, "maxRecordChars": 32768}
S_LIST = ("List past conversation sessions in chronological order with sessionIndex, sessionId and turnCount. "
          "Paginate with cursor and limit.")
S_SEARCH = ("Full-text search across all past session logs (BM25 ranking; plain words, no operators). Higher scores "
            "rank better. Optionally filter by sessionIds or role. Use sessions_read with sessionId and seq to read "
            "surrounding context.")
S_READ = ("Read verbatim turns of a single session. Optionally specify fromSeq and toSeq (0-based turn indices) to "
          "read a window around a search hit.")
S_TOOLS = {
    "sessions_list": (S_LIST, {"cursor": _NN, "limit": _POS}, []),
    "sessions_search": (S_SEARCH, {"query": {"type": "string", "minLength": 1},
                                   "sessionIds": {"type": ["array", "null"], "items": {"type": "string"}},
                                   "role": {"type": ["string", "null"], "enum": ["user", "assistant", None]},
                                   "limit": _POS}, ["query"]),
    "sessions_read": (S_READ, {"sessionId": {"type": "string", "minLength": 1}, "fromSeq": _NN, "toSeq": _NN,
                               "limit": _POS}, ["sessionId"]),
}


def add_episode(hs: HS, episode: int, turns: list[dict]) -> None:
    """One completed episode as its own session (log_mcp.add_episode's rows, in Hindsight)."""
    hs.append(f"episode_{episode}", [{"id": f"t{i}", "role": t["role"], "content": t["content"]}
                                     for i, t in enumerate(turns)])


class Sessions:
    def __init__(self) -> None:
        self.hs = HS()

    def _all(self) -> list[dict]:
        items = self.hs.sessions()["items"]
        idx = lambda s: int(s["session_id"].rsplit("_", 1)[-1]) if s["session_id"].rsplit("_", 1)[-1].isdigit() else 0
        return sorted(({"sessionIndex": idx(s), "sessionId": s["session_id"], "turnCount": s["turn_count"]}
                       for s in items), key=lambda s: s["sessionIndex"])

    def sessions_list(self, a: dict) -> dict:
        rows = self._all()
        cursor = a.get("cursor") or 0
        limit = min(a.get("limit") or S_POLICY["maxListResults"], S_POLICY["maxListResults"])
        page = rows[cursor:cursor + limit]
        return {"totalSessions": len(rows), "sessions": page,
                "nextCursor": cursor + len(page) if cursor + len(page) < len(rows) else None, "policy": S_POLICY}

    def sessions_search(self, a: dict) -> dict:
        limit = min(a.get("limit") or S_POLICY["maxSearchResults"], S_POLICY["maxSearchResults"])
        r = self.hs.search(a["query"], limit, session_ids=a.get("sessionIds") or None, role=a.get("role") or None)
        return {"hits": [{"sessionId": h["session_id"], "seq": h["seq"] - 1, "role": h["role"], "score": h["score"],
                          "snippet": h["snippet"]} for h in r["hits"]], "more": r["more"], "policy": S_POLICY}

    def sessions_read(self, a: dict) -> dict:
        limit = min(a.get("limit") or S_POLICY["maxReadTurns"], S_POLICY["maxReadTurns"])
        to = a.get("toSeq")
        r = self.hs.turns(a["sessionId"], (a.get("fromSeq") or 0) + 1, None if to is None else to + 1, limit)
        turns, left = [], S_POLICY["maxRecordChars"]
        for t in r["items"]:
            text = _text(t)
            cut = text[:max(256, left)]
            left = max(0, left - len(cut))
            turns.append({"seq": t["seq"] - 1, "role": t["role"], "content": cut, "truncated": len(cut) < len(text)})
        return {"sessionId": a["sessionId"], "turns": turns, "more": r["more"], "policy": S_POLICY}


# ---------------------------------------------------------------- TriageBench (Hermes' session_search)
H_DESC = ("Search or read past conversations (full-text, BM25), or scroll inside one. Three shapes, picked by args: "
          "`query` = discovery (best-matching messages, each with its session_id, seq and the words around the match); "
          "`session_id` (+ optional `around_seq`, `window`) = read a session, or a window of messages around a hit; no "
          "args = browse recent sessions. Results are actual stored messages, no LLM. Use for questions about past "
          "conversations: 'what did we do about X', 'where did we leave Y'.")
H_TOOLS = {"session_search": (H_DESC, {
    "query": {"type": "string", "description": "Plain words to find in past sessions. Omit to browse."},
    "limit": {"type": "integer", "description": "Max hits (discovery, default 10, max 25) or sessions (browse, default 10)."},
    "after": {"type": "string", "description": "Discovery only. Only messages from this ISO date/datetime on."},
    "before": {"type": "string", "description": "Discovery only. Only messages before this ISO date/datetime."},
    "role_filter": {"type": "string", "enum": ["user", "assistant"], "description": "Discovery only. One role."},
    "session_id": {"type": "string", "description": "Read shape: the session to read, from a discovery hit."},
    "around_seq": {"type": "integer", "description": "Read shape: center the window on this message seq."},
    "window": {"type": "integer", "description": "Read shape with around_seq: messages on each side (default 5, max 20)."},
}, [])}


class Hermes:
    def __init__(self) -> None:
        self.hs = HS()

    def session_search(self, a: dict) -> dict:
        if sid := (a.get("session_id") or "").strip():
            if a.get("around_seq") is not None:
                w = max(1, min(int(a.get("window") or 5), 20))
                r = self.hs.turns(sid, int(a["around_seq"]) - w, int(a["around_seq"]) + w, 2 * w + 1)
            else:
                r = self.hs.turns(sid, 1, None, 200)
            return {"session_id": sid, "messages": [{"seq": t["seq"], "role": t["role"], "at": t["at"],
                                                     "content": _text(t)[:4000]} for t in r["items"]], "more": r["more"]}
        q = (a.get("query") or "").strip()
        if not q:
            r = self.hs.sessions(limit=max(1, min(int(a.get("limit") or 10), 10)))
            return {"sessions": [{"session_id": s["session_id"], "turns": s["turn_count"],
                                  "last_active": s.get("last_event_at")} for s in r["items"]]}
        r = self.hs.search(q, max(1, min(int(a.get("limit") or 10), 25)), start_date=a.get("after") or None,
                           end_date=a.get("before") or None, role=a.get("role_filter") or None)
        return {"hits": [{"session_id": h["session_id"], "seq": h["seq"], "role": h["role"], "at": h["at"],
                          "snippet": h["snippet"]} for h in r["hits"]], "more": r["more"]}


def serve(kind: str) -> None:
    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server
    impl, tools = {"log": (Log, L_TOOLS), "sessions": (Sessions, S_TOOLS), "hermes": (Hermes, H_TOOLS)}[kind]
    store, server = impl(), Server("log")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [types.Tool(name=name, description=desc, inputSchema={"type": "object", "properties": p, "required": req})
                for name, (desc, p, req) in tools.items()]

    @server.call_tool()
    async def call_tool(name: str, args: dict) -> list[types.TextContent]:
        try:
            res = json.dumps(await anyio.to_thread.run_sync(getattr(store, name), args or {}), default=str)
        except Exception as e:  # the agent sees the error
            res = json.dumps({"error": f"{type(e).__name__}: {e}"})
        return [types.TextContent(type="text", text=res)]

    async def main() -> None:
        async with stdio_server() as (r, w):
            await server.run(r, w, server.create_initialization_options())
    anyio.run(main)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("seed-dolphin")
    d.add_argument("--life-sim", required=True)
    d.add_argument("--bank", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--kind", choices=("log", "sessions", "hermes"), required=True)
    a = ap.parse_args()
    seed_dolphin(a.life_sim, a.bank) if a.cmd == "seed-dolphin" else serve(a.kind)
    sys.exit(0)
