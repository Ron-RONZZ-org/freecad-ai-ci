"""Replay the transcript's Python snippets, in order, up to one block.

A session that dies before a save leaves the conversation file as the only
record of what was built. Replay is the recovery path: run the snippets again,
in order, into the same session. Two properties matter:

  * **The pre-check covers the whole batch.** Later snippets depend on earlier
    state (``App.ActiveDocument``, objects the first snippet created), so
    pre-checking them one by one would reject code that runs fine in sequence.
  * **Generated code that aborts FreeCAD is caught before the live run.** An
    OCC abort kills the process, not just the ``exec`` call, so the only safe
    place to find it is the headless child.
"""

import os
from unittest.mock import patch

import pytest

from freecad_ai.core import replay
from freecad_ai.core.executor import ExecutionResult


def _assistant(*blocks):
    text = "\n\n".join(f"```python\n{block}\n```" for block in blocks)
    return {"role": "assistant", "content": text}


MESSAGES = [
    {"role": "user", "content": "build it"},
    _assistant("a = 1", "b = 2"),
    {"role": "user", "content": "fix it"},
    _assistant("c = 3"),
]


class TestCollectSnippets:
    """The reference is resolved against the transcript, never guessed."""

    def test_collects_up_to_the_chosen_block(self):
        snippets = replay.collect_snippets(MESSAGES, 1, 0)
        assert [s.code.strip() for s in snippets] == ["a = 1"]

    def test_includes_earlier_messages_in_order(self):
        snippets = replay.collect_snippets(MESSAGES, 3, 0)
        assert [s.code.strip() for s in snippets] == ["a = 1", "b = 2", "c = 3"]
        assert [(s.message_index, s.block_index) for s in snippets] == [
            (1, 0), (1, 1), (3, 0)]

    def test_a_later_block_includes_the_earlier_blocks_of_its_message(self):
        snippets = replay.collect_snippets(MESSAGES, 1, 1)
        assert [s.code.strip() for s in snippets] == ["a = 1", "b = 2"]

    def test_text_content_blocks_are_read(self):
        messages = [{
            "role": "assistant",
            "content": [{"type": "text", "text": "```python\nx = 1\n```"}],
        }]
        assert replay.collect_snippets(messages, 0, 0)[0].code.strip() == "x = 1"

    def test_user_messages_contribute_no_code(self):
        snippets = replay.collect_snippets(MESSAGES, 3, 0)
        assert all(s.message_index != 0 and s.message_index != 2 for s in snippets)

    def test_target_must_be_an_assistant_message(self):
        assert replay.collect_snippets(MESSAGES, 2, 0) == []

    def test_out_of_range_reference_is_empty(self):
        assert replay.collect_snippets(MESSAGES, 99, 0) == []
        assert replay.collect_snippets(MESSAGES, -1, 0) == []
        assert replay.collect_snippets(MESSAGES, 1, 9) == []

    def test_non_python_fences_are_ignored(self):
        messages = [{"role": "assistant",
                     "content": "```javascript\nconsole.log(1)\n```"}]
        assert replay.collect_snippets(messages, 0, 0) == []


class TestBuildBatch:
    def test_batch_keeps_order_and_names_positions(self):
        batch = replay.build_batch(replay.collect_snippets(MESSAGES, 3, 0))
        assert batch.index("snippet 1/3") < batch.index("a = 1")
        assert batch.index("a = 1") < batch.index("snippet 2/3")
        assert batch.index("snippet 2/3") < batch.index("snippet 3/3")
        assert "message 1, block 1" in batch

    def test_empty_batch_is_empty(self):
        assert replay.build_batch([]) == ""


class TestPrecheck:
    def test_runs_one_batch_with_a_budget_scaled_by_snippet_count(self):
        snippets = replay.collect_snippets(MESSAGES, 3, 0)
        with patch.object(replay, "_sandbox_test",
                          return_value=(True, "")) as sandbox:
            ok, error = replay.precheck(snippets, timeout=10)
        assert (ok, error) == (True, "")
        assert sandbox.call_args.args[0].count("# ---- replay snippet") == 3
        assert sandbox.call_args.kwargs["timeout"] == 30

    def test_budget_is_capped(self):
        snippets = [replay.ReplaySnippet(0, 0, "x = 1")] * 200
        with patch.object(replay, "_sandbox_test",
                          return_value=(True, "")) as sandbox:
            replay.precheck(snippets, timeout=30)
        assert sandbox.call_args.kwargs["timeout"] == replay._MAX_PRECHECK_TIMEOUT

    def test_no_snippets_needs_no_child_process(self):
        with patch.object(replay, "_sandbox_test") as sandbox:
            assert replay.precheck([]) == (True, "")
        assert not sandbox.called


class TestRunReplay:
    def test_precheck_failure_executes_nothing(self):
        snippets = replay.collect_snippets(MESSAGES, 3, 0)
        with patch.object(replay, "_sandbox_document_copy", return_value=None), \
             patch.object(replay, "precheck",
                          return_value=(False, "Sandbox: code CRASHED FreeCAD")):
            outcome = replay.run_replay(snippets)
        assert not outcome.precheck_ok
        assert outcome.error == "Sandbox: code CRASHED FreeCAD"
        assert outcome.results == []

    def test_executes_each_snippet_and_stops_at_the_failure(self):
        snippets = replay.collect_snippets(MESSAGES, 3, 0)
        results = [
            ExecutionResult(True, "", "", "a = 1"),
            ExecutionResult(False, "", "boom", "b = 2"),
        ]
        with patch.object(replay, "_sandbox_document_copy", return_value=None), \
             patch.object(replay, "precheck", return_value=(True, "")), \
             patch.object(replay, "execute_code",
                          side_effect=results) as execute:
            outcome = replay.run_replay(snippets)
        assert execute.call_count == 2, "the third snippet must not run after a failure"
        assert outcome.snippets_run == 2
        assert outcome.failed_index == 1
        assert not outcome.ok
        assert execute.call_args.kwargs.get("sandbox") is False

    def test_all_successes_are_ok(self):
        snippets = replay.collect_snippets(MESSAGES, 3, 0)
        results = [ExecutionResult(True, "", "", s.code) for s in snippets]
        with patch.object(replay, "_sandbox_document_copy", return_value=None), \
             patch.object(replay, "precheck", return_value=(True, "")), \
             patch.object(replay, "execute_code", side_effect=results):
            outcome = replay.run_replay(snippets)
        assert outcome.ok
        assert outcome.snippets_run == 3
        assert outcome.failed_index is None

    def test_precheck_copy_of_the_current_document_is_removed(self, tmp_path):
        path = tmp_path / "base.FCStd"
        path.write_text("<FCStd/>")
        with patch.object(replay, "_sandbox_document_copy",
                          return_value=str(path)), \
             patch.object(replay, "precheck", return_value=(True, "")), \
             patch.object(replay, "execute_code",
                          return_value=ExecutionResult(True, "", "", "x = 1")):
            replay.run_replay([replay.ReplaySnippet(0, 0, "x = 1")])
        assert not path.exists()

    def test_precheck_sees_a_copy_of_the_document_when_one_is_open(self):
        with patch.object(replay, "_sandbox_document_copy",
                          return_value="/tmp/base.FCStd"), \
             patch.object(replay, "precheck",
                          return_value=(True, "")) as check, \
             patch("os.unlink"):
            replay.run_replay([replay.ReplaySnippet(0, 0, "x = 1")])
        assert check.call_args.kwargs["document_path"] == "/tmp/base.FCStd"


class TestDescribeSnippets:
    def test_one_line_per_snippet_with_its_position(self):
        text = replay.describe_snippets(replay.collect_snippets(MESSAGES, 3, 0))
        lines = text.splitlines()
        assert len(lines) == 3
        assert "message 1, block 1" in lines[1]
        assert "a = 1" in lines[0]


class TestParseRef:
    """The Replay link is rendered as HTML and decoded on click; the two must
    agree or the button silently does nothing.

    This module stays free of Qt/UI imports so CI (which ignores every test
    file that touches the UI layer) still runs the replay suite; the rendered
    side of the round-trip is asserted beside the button in
    ``test_plan_truncation.py``.
    """

    def test_parses_a_well_formed_ref(self):
        assert replay.parse_ref("replay:4:2") == (4, 2)

    def test_rejects_other_anchors(self):
        assert replay.parse_ref("execute:abc") is None
        assert replay.parse_ref("copy:abc") is None
        assert replay.parse_ref("replay:not-an-int") is None
        assert replay.parse_ref("replay:1") is None
        assert replay.parse_ref("") is None


class TestIllustrativeBlocks:
    """A model puts API examples inside prose, often indented under a list
    item. They are not part of what built the document, and running one fails
    at its first line — stopping the replay before the snippets that matter."""

    MESSAGES = [
        {"role": "assistant", "content": (
            "Main script:\n```python\nimport FreeCAD as App\n"
            "doc = App.newDocument('X')\n```\n\n"
            "Or, for one line:\n\n"
            "   ```python\n   Draft.makeShapeString('A', '/tmp/font.ttf', 10)\n   ```\n")},
        {"role": "assistant", "content": "```python\ndoc.recompute()\n```"},
    ]

    def test_an_indented_fragment_is_skipped(self):
        snippets = replay.collect_snippets(self.MESSAGES, 1, 0)
        assert [s.code.strip().splitlines()[0] for s in snippets] == [
            "import FreeCAD as App", "doc.recompute()"]

    def test_a_fragment_target_cannot_be_replayed_to(self):
        assert replay.collect_snippets(self.MESSAGES, 0, 1) == []
