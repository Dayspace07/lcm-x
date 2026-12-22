"""I1 with a host that shows the send time before user rows (Hermes ``gateway.message_timestamps``).

One chat, lived twice: with the times and without. The agent is built anew at every turn and the chat is compacted twice,
the first time with a question glued behind LCM's own block. The time is how the host shows a row, not a new row: both
must end with the same rows in the store, and no summary may be written from LCM's own block.
"""
from itertools import count
import re
from shutil import copytree, rmtree

import pytest

from hermes_lcm import host_uid_emit

from tests import test_issue_1674_known_ids as known_ids
from tests.test_host_time_prefix_summary import an_older_version, stamped
from tests.test_issue_1674_known_ids import PAD, Chat, deepcopy, loaded, opened, stored
from tests.test_issue_581_582_store_complete_survival import summaries as summaries

TIME = re.compile(r"\[[A-Z][a-z]{2} \d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC\] ")


def plain(rows):
    return [dict(row) for row in rows]


def saved(chat, rows, returned):
    """The host's record after a compaction: its own rows with their clean text, and LCM's block as LCM returned it."""
    own = {row["message_uid"]: row for row in rows}
    return [own[row["message_uid"]] if "Summary (d" not in str(row["content"]) and row.get("message_uid") in own
            else chat.row(f"block-{next(chat.clock)}", row["role"], row["content"]) for row in returned]


def without_clock(rows):
    return [{key: value for key, value in row.items() if key != "timestamp"} for row in rows]


def talked(path, show, turns, compacted, said=None, clocks=True):
    """The chat, and the host's rows after it. ``said``: what the person wrote in a turn, by its number. ``clocks``:
    whether a row has its ``timestamp`` in the turn it was sent in already, or only when the host loads it later."""
    chat, rows, glued = Chat(), [], 0
    said = {**dict.fromkeys((3, 4, 11, 15), "yes"), **(said or {})}
    path.mkdir()
    for number in range(turns):
        turn = chat.turn(f"t{number}", texts=(said.get(number), None, None))
        with opened(path) as engine:
            now = show([*loaded(rows), turn[0]])
            live = [*now[:-1], *(plain if clocks else without_clock)(now[-1:])]
            engine.ingest(deepcopy(live))
            live, rows = [*live, *(plain if clocks else without_clock)(turn[1:])], [*rows, *turn]
            engine.ingest(deepcopy(live))
            if number in compacted:
                live = engine.compress(deepcopy(live), current_tokens=40_000, force=True)
                assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
                rows = saved(chat, rows, live)
                glued += not rows[0]["content"].endswith("]")
                engine.ingest(deepcopy(live))
    assert glued, "the shape under test: a question behind LCM's own block in one row"
    return chat, loaded(rows)


def lived(path, show):
    """(stored rows, rows behind the summaries), each as role and text without the host's time."""
    _chat, rows = talked(path, show, 18, (8, 14))
    with opened(path) as engine:
        engine.ingest(deepcopy(show(rows)))
        kept = {row["store_id"]: (row["role"], TIME.sub("", str(row["content"])))
                for row in engine._store.get_session_messages("S", limit=100_000)}
        leaves = [node for node in engine._dag.get_session_nodes("S") if node.source_type == "messages"]
        return list(kept.values()), [[kept[at] for at in node.source_ids] for node in leaves]


@pytest.mark.issue(3774)
def test_the_store_is_the_same_with_and_without_the_hosts_times(tmp_path, summaries):
    rows, sources = lived(tmp_path / "plain", plain)
    timed_rows, timed_sources = lived(tmp_path / "times", stamped)
    assert len(rows) == 18 * 4 and len(sources) == 2
    assert timed_rows == rows
    assert timed_sources == sources


@pytest.mark.issue(3774)
@pytest.mark.parametrize("host_ids", [True, False], ids=["host ids", "no host ids"])
@pytest.mark.parametrize("case", ["times from the start", "times turned on later", "a pasted time"])
def test_a_question_glued_behind_our_block_is_known_again(tmp_path, summaries, monkeypatch, host_ids, case):
    """The question keeps the time the host showed before it, and the row it stands in has the block's own time. Opened
    from a copy (a restored backup, a moved home) the chat is known by its rows alone, and none may be stored twice."""
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", host_ids)
    turns = count()

    def times(rows):  # turned on later: the question is in the store without its time when it is glued with it
        return plain(rows) if case == "times turned on later" and next(turns) < 8 else stamped(rows)

    line = "disk full" + PAD
    said = {2: line, 7: "[Mon 2026-09-21 10:00:00 UTC] " + line} if case == "a pasted time" else {}

    def added(name, show):
        chat, rows = talked(tmp_path / name, show, 9, (8,), said)
        for number, role in enumerate(("user", "assistant") * 4):
            rows += loaded([chat.row(f"short-{number}", role)])
            with opened(tmp_path / name) as engine:
                engine.ingest(deepcopy(show(rows)))
        rows.append(chat.row("after", "user"))
        copytree(tmp_path / name, tmp_path / f"{name}-copy")
        for _load in range(3):
            with opened(tmp_path / f"{name}-copy") as engine:
                before = len(stored(engine))
                engine.ingest(deepcopy(show(rows)))
                yield len(stored(engine)) - before

    assert list(added("times", times)) == list(added("plain", plain)) == [1, 0, 0]


@pytest.mark.issue(3774)
@pytest.mark.parametrize("show", [stamped, plain], ids=["times", "no times"])
def test_a_row_the_host_wrote_anew_with_another_time_is_not_stored_again(tmp_path, summaries, monkeypatch, show):
    """#1674 with the times shown: the host keeps the message's id, and the time before the text is the new one."""
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    chat, path = Chat(), tmp_path / "chat"
    known_ids.lived(path, chat)
    rows = known_ids.new_times(chat)
    for number in range(2):
        rows = [*rows, chat.row(f"after-{number}", "user")]
        assert [row[0] for row in known_ids.started(path, show(rows))] == ["user"]


@pytest.mark.issue(3774)
@pytest.mark.parametrize("turns", [10, 13])
@pytest.mark.parametrize("clocks", [True, False], ids=["a time on every row", "a time on loaded rows only"])
@pytest.mark.parametrize("show", [stamped, plain], ids=["times still on", "times turned off"])
def test_a_store_from_an_older_version_takes_no_more_rows_than_before(tmp_path, summaries, monkeypatch, show, clocks, turns):
    """An older version stored LCM's own block behind the time, with a question glued to it. The block is in the chat the
    host sends after the upgrade too: every row the older version knew again must be known again. With 10 turns the proof
    of the compaction still speaks for the chat, and the older version wrote it with the times in it."""
    home = tmp_path / "home"

    def loads(path):  # the store at its own place, where that proof counts, and a copy of it
        if path.exists():
            rmtree(path)
        copytree(tmp_path / "kept", path)
        for _load in range(3):
            with opened(path) as engine:
                before = len(stored(engine))
                engine.ingest(deepcopy(show(rows)))
                yield len(stored(engine)) - before

    with an_older_version(monkeypatch):
        chat, rows = talked(home, stamped, turns, (8,), clocks=clocks)
        rows.append(chat.row("after", "user"))
        with opened(home) as engine:
            assert any(r[0] == "user" and TIME.match(r[1]) and "Summary (d" in r[1] for r in stored(engine))
        copytree(home, tmp_path / "kept")
        older = [*loads(home), *loads(tmp_path / "older")]
    now = [*loads(home), *loads(tmp_path / "now")]
    assert all(new <= old for new, old in zip(now, older)), (now, older)
