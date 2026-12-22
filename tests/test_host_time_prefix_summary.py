"""A host that prefixes user rows with their send time (Hermes ``gateway.message_timestamps``) also prefixes LCM's own
summary block when it loads the chat anew: LCM hands that block over as a user row without the host's summary flag. The
block must stay generated context. Stored as a user message, the next summary reads LCM's own text as the person's words."""
from datetime import datetime, timezone

import pytest

from hermes_lcm import host_uid_emit

from tests.test_issue_1674_known_ids import Chat, deepcopy, lived, loaded, opened, stored
from tests.test_issue_581_582_store_complete_survival import summaries as summaries


@pytest.fixture(autouse=True, params=["", "shadow", "on", "off"])
def id_mode(monkeypatch, request):
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    if request.param:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)
    else:
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)


def stamped(rows):
    """What Hermes sends: every user row starts with ``[Tue 2026-12-22 02:23:39 GMT] ``."""
    out = []
    for row in rows:
        row = dict(row)
        if row["role"] == "user":
            row.setdefault("timestamp", 1_790_000_000.25)  # Hermes keeps a time on every row it stores, LCM's block too
            when = datetime.fromtimestamp(row["timestamp"], timezone.utc)
            row["content"] = f"[{when:%a %Y-%m-%d %H:%M:%S} UTC] {row['content']}"
        out.append(row)
    return out


def lived_alone(path, chat):
    """One request, then a long run of calls: the compaction keeps the request itself in its block (the objective)."""
    path.mkdir()
    with opened(path) as engine:
        rows = [chat.row("ask", "user", "fix the lamp in the hall")]
        for number in range(12):
            rows += [chat.call(f"c{number}", f"call-{number}"), chat.result(f"r{number}", f"call-{number}")]
        engine.ingest(deepcopy(rows))
        out = engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        chat.rows = [r if r.get("message_uid") else chat.row(f"head-{at}", r["role"], r["content"]) for at, r in enumerate(out)]
        engine.ingest(deepcopy(chat.rows))
    return chat.rows


@pytest.mark.parametrize("objective", [False, True])
def test_own_summary_block_behind_a_host_time_is_not_stored_as_a_user_message(tmp_path, summaries, objective):
    chat, path = Chat(), tmp_path / "chat"
    lived_alone(path, chat) if objective else lived(path, chat)
    rows = loaded(chat.rows if objective else chat.rows[:-2])
    block = next(r for r in rows if r["role"] == "user" and "Summary (d" in r["content"])
    assert block["content"].startswith("[Current user objective preserved") == objective
    new = chat.row("after", "user")
    with opened(path) as engine:
        before = len(stored(engine))
        engine.ingest(deepcopy(stamped([*rows, new])))
        added = stored(engine)[before:]
    assert [r for r in added if "Summary (d" in str(r[1])] == []
    assert len([r for r in added if r[0] == "user"]) == 1, added


@pytest.mark.parametrize("objective", [False, True])
def test_the_next_compaction_does_not_summarise_its_own_block(tmp_path, summaries, objective, monkeypatch):
    """The effect: a summary written from LCM's own text, which then stands in the chat as something the person said."""
    chat, path = Chat(), tmp_path / "chat"
    lived_alone(path, chat) if objective else lived(path, chat)
    rows = loaded(chat.rows if objective else chat.rows[:-2])
    more = [m for n in range(8) for m in chat.turn(f"later-{n}")]
    with opened(path) as engine:
        sent = stamped([*rows, *more])
        engine.ingest(deepcopy(sent))
        out = engine.compress(deepcopy(sent), current_tokens=40_000, force=True)
        texts = {row["store_id"]: str(row["content"]) for row in engine._store.get_session_messages("S", limit=100_000)}
        leaves = [n for n in engine._dag.get_session_nodes("S") if n.source_type == "messages"]
        read = [texts[i] for n in leaves for i in n.source_ids if i in texts]
    assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
    assert [t[:90] for t in read if "Summary (d" in t] == []
    assert sum(str(r.get("content")).count("[Expand for details:") for r in out if r["role"] == "user") <= 2


def test_a_person_who_quotes_a_summary_behind_a_host_time_is_still_stored(tmp_path, summaries):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = loaded(chat.rows[:-2])
    block = next(r for r in rows if r["role"] == "user" and "Summary (d" in r["content"])
    quote = chat.row("quote", "user", "why does it say this?\n\n" + block["content"])
    with opened(path) as engine:
        before = len(stored(engine))
        engine.ingest(deepcopy(stamped([*rows, quote])))
        added = stored(engine)[before:]
    assert any("why does it say this?" in str(r[1]) for r in added)


def test_the_prompt_is_stored_once_when_the_host_takes_its_time_off_after_the_turn(tmp_path, summaries):
    """Hermes sends the live prompt with its time and, when the turn ends, puts the clean text back on the same row."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = loaded(chat.rows[:-2])
    for number in range(3):
        prompt = chat.row(f"live-{number}", "user", f"please look at lamp {number}")
        with opened(path) as engine:
            before = len(stored(engine))
            live = stamped([*rows, prompt])
            engine.ingest(deepcopy(live))
            live[-1]["content"] = prompt["content"]
            answer = chat.row(f"live-{number}-answer", "assistant", f"lamp {number} is fine")
            engine.ingest(deepcopy([*live, answer]))
            added = [r[1] for r in stored(engine)[before:]]
        assert len([c for c in added if f"lamp {number}" in str(c)]) == 2, added
        rows = [*rows, prompt, {k: v for k, v in answer.items() if k != "timestamp"}]
