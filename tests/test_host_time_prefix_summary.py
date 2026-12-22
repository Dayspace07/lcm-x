"""A host that prefixes user rows with their send time (Hermes ``gateway.message_timestamps``) also prefixes LCM's own
summary block when it loads the chat anew: LCM hands that block over as a user row without the host's summary flag. The
block must stay generated context. Stored as a user message, the next summary reads LCM's own text as the person's words."""
from contextlib import contextmanager
from datetime import datetime, timezone
from shutil import copytree

import pytest

from hermes_lcm import host_uid, host_uid_emit, message_content, reconcile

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


@contextmanager
def an_older_version(monkeypatch):
    """LCM before it knew the host's time: a row is the text the host sent, time included."""
    with monkeypatch.context() as old:
        for module in (host_uid, reconcile):
            old.setattr(module, "host_time_end", lambda *_: 0, raising=False)
        old.setattr(reconcile, "_without_glued_host_time", lambda text, *_: text, raising=False)
        yield


@pytest.mark.parametrize("times", [True, False], ids=["times still on", "times turned off"])
def test_rows_an_older_version_stored_behind_a_time_are_not_stored_again(tmp_path, summaries, monkeypatch, times):
    """After the upgrade the same rows come back with the time or, once the person turned the setting off, without it."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = [*loaded(chat.rows[:-2]), chat.row("asked", "user")]
    with an_older_version(monkeypatch), opened(path) as engine:
        engine.ingest(deepcopy(stamped(rows)))
        old = stored(engine)
    behind_a_time = [r[1] for r in old if r[0] == "user" and str(r[1]).startswith("[Mon ")]
    assert any("Summary (d" in text for text in behind_a_time) and any("] asked" in text for text in behind_a_time)
    rows += [*loaded([chat.row("asked-answer", "assistant")]), chat.row("after", "user")]
    for _load in range(2):
        with opened(path) as engine:
            engine.ingest(deepcopy(stamped(rows) if times else rows))
            now = stored(engine)
    assert now[:len(old)] == old  # what is stored stays as it is: this repairs nothing
    assert [r[0] for r in now[len(old):]] == ["assistant", "user"], now[len(old):]


class BrokenClock(dict):
    def get(self, key, default=None):
        if key == "timestamp":
            raise RuntimeError("the host cannot read its clock")
        return super().get(key, default)


@pytest.mark.parametrize("sent_at", ["missing", None, "soon", 0.0, 1_790_000_001.25, True, float("nan"), "raises"])
def test_a_time_that_the_row_does_not_prove_changes_nothing(tmp_path, summaries, monkeypatch, sent_at):
    """No ``timestamp`` that can be read, or one of another second: every row is read as before, with the time as part of
    its text. Nothing is dropped; LCM's own block is then still stored as a user row, as it was."""
    chat = Chat()
    lived(tmp_path / "chat", chat)
    rows = [*loaded(chat.rows[:-2]), chat.row("asked", "user")]
    sent = [{k: v for k, v in row.items() if k != "timestamp"} for row in stamped(rows)]
    if sent_at != "missing":
        sent = [(BrokenClock if sent_at == "raises" else dict)(row, timestamp=sent_at) if row["role"] == "user" else row
                for row in sent]

    def loads(path):
        copytree(tmp_path / "chat", path)
        for _load in range(2):
            with opened(path) as engine:
                engine.ingest(deepcopy(sent))
                yield stored(engine)

    now = list(loads(tmp_path / "now"))
    assert {row["content"] for row in sent if "Summary (d" in str(row["content"]) or row is sent[-1]} <= {r[1] for r in now[0]}
    with an_older_version(monkeypatch):
        assert list(loads(tmp_path / "older")) == now


def test_a_send_time_that_comes_as_text_proves_the_time_too(tmp_path, summaries):
    """LCM keeps a ``timestamp`` in ISO form as the same number, so it must read it the same way here."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    sent = stamped([*loaded(chat.rows[:-2]), chat.row("asked", "user")])
    for row in sent:
        if "timestamp" in row:
            row["timestamp"] = datetime.fromtimestamp(row["timestamp"], timezone.utc).isoformat()
    for again in (False, True):
        with opened(path) as engine:
            before = len(stored(engine))
            engine.ingest(deepcopy(sent))
            added = [r[1] for r in stored(engine)[before:] if r[0] == "user"]
        assert ["] asked" in text for text in added] == ([] if again else [True]), added


@pytest.mark.parametrize("shown, proven", [
    ("[Mon 2026-09-21 14:13:20 UTC] ", True),
    ("[Mon 2026-09-21 16:13:20 CEST] ", True),
    ("[Mon 2026-09-21 19:58:20 +0545] ", True),
    ("[Tue 2026-09-22 04:13:20 +14] ", True),
    ("[Mon 2026-09-21 14:13:21 UTC] ", False),  # another second
    ("[Mon 2026-09-21 14:14:20 UTC] ", False),  # another minute
    ("[Sun 2026-09-20 14:13:20 UTC] ", False),  # another day: no time zone is that far
    ("[Mon 2026-13-21 14:13:20 UTC] ", False),
    ("on [Mon 2026-09-21 14:13:20 UTC] ", False),
])
def test_what_proves_a_time(shown, proven):
    assert message_content.host_time_end(shown + "disk full", 1_790_000_000.25) == (len(shown) if proven else 0)


PASTED = "[Mon 2026-09-21 10:00:00 UTC] disk full", "[Mon 2026-09-21 11:00:00 UTC] disk full", "disk full"


@pytest.mark.parametrize("show", [stamped, list], ids=["times on", "no times"])
@pytest.mark.parametrize("first, then", [(0, 1), (0, 2), (2, 0)])
def test_a_pasted_time_is_never_taken_for_the_hosts(tmp_path, summaries, show, first, then):
    """A line from a log, taken back and sent again with another time: the time is all that is new, and it is the person's."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    rows = loaded([row for number in range(3) for row in chat.turn(f"t{number}")])
    for at, text in enumerate((PASTED[first], PASTED[then])):
        pasted = chat.row(f"pasted-{at}", "user", text)
        for _load in range(2):
            with opened(path) as engine:
                engine.ingest(deepcopy(show([*rows, pasted])))
                said = [str(r[1]) for r in stored(engine) if "disk full" in str(r[1])]
        assert len(said) == at + 1 and said[at].endswith(text), said
