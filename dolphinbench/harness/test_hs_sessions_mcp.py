"""Raw log on Hindsight sessions (hs_sessions_mcp.py): the tools against a fake session API, no server."""
import hs_sessions_mcp as m


class FakeHS:
    """Hindsight's session API over a dict: 1-based seqs, substring search."""

    def __init__(self) -> None:
        self.s: dict[str, list[dict]] = {}

    def append(self, sid, messages):
        self.s.setdefault(sid, []).extend(messages)

    def _turn(self, sid, i, t):
        return {"session_id": sid, "seq": i + 1, "role": t["role"], "at": None, "content": t["content"]}

    def search(self, q, limit, session_ids=None, role=None, **_):
        hits = [{**self._turn(sid, i, t), "score": 1.0, "snippet": t["content"]}
                for sid, ts in self.s.items() if not session_ids or sid in session_ids
                for i, t in enumerate(ts) if q in t["content"] and (not role or t["role"] == role)]
        return {"hits": hits[:limit], "more": len(hits) > limit}

    def turns(self, sid, from_seq=1, to_seq=None, limit=100):
        items = [self._turn(sid, i, t) for i, t in enumerate(self.s[sid])
                 if from_seq <= i + 1 <= (to_seq or 10**9)][:limit]
        return {"items": items, "more": False}

    def sessions(self, limit=500, offset=0):
        return {"items": [{"session_id": k, "turn_count": len(v)} for k, v in reversed(self.s.items())]}


def test_sessions_kind_keeps_zero_based_seqs():
    hs = FakeHS()
    m.add_episode(hs, 2, [{"role": "user", "content": "Top customer?"}])
    m.add_episode(hs, 1, [{"role": "user", "content": "How many orders?"},
                          {"role": "assistant", "content": "QUERY select count(*) from orders"},
                          {"role": "user", "content": "FEEDBACK: no such table: orders"}])
    s = m.Sessions.__new__(m.Sessions)
    s.hs = hs
    assert [x["sessionId"] for x in s.sessions_list({})["sessions"]] == ["episode_1", "episode_2"]
    hit = s.sessions_search({"query": "no such table"})["hits"][0]
    assert (hit["sessionId"], hit["seq"]) == ("episode_1", 2)
    assert s.sessions_search({"query": "orders", "role": "assistant"})["hits"][0]["seq"] == 1
    read = s.sessions_read({"sessionId": "episode_1", "fromSeq": 2, "toSeq": 2})["turns"]
    assert [(t["seq"], t["content"][:8]) for t in read] == [(2, "FEEDBACK")]


def test_log_kind_caps_the_read_window():
    hs = FakeHS()
    hs.append(m.THREAD, [{"role": "user", "content": f"2026-09-{i % 28 + 1:02d} message {i}"} for i in range(100)])
    log = m.Log.__new__(m.Log)
    log.hs = hs
    assert log.log_search({"query": "message 7", "limit": 99})["hits"][0]["seq"] == 8
    read = log.log_read({"fromSeq": 1, "toSeq": 100})
    assert len(read["messages"]) == m.L_POLICY["maxReadMessages"] and read["more"]
