"""Replay the Python snippets of a conversation up to a chosen one.

The transcript is the only durable record of what the AI built: conversation
files are written after every exchange, while the document is whatever the user
last saved. When a session dies before a save, the snippets in the transcript
are the recovery path — but only if they run in order, into the same session,
exactly as they ran then.

Replay is therefore deliberately literal. It takes the code blocks of every
assistant message up to the chosen block, concatenates them in transcript
order, pre-checks the batch headlessly, and only then executes one block at a
time in the live session. Generated code that aborts FreeCAD (an OCC abort is a
process death, not a Python exception) is caught by the pre-check and costs
nothing; the live session never sees it.

Scope: code blocks only. Tool calls are a different execution path and are not
replayed.
"""

import os
from dataclasses import dataclass, field

from .active_document import get_synced_active_document
from .executor import (
    _configured_timeout,
    _sandbox_document_copy,
    _sandbox_test,
    execute_code,
    extract_code_blocks,
)

#: A replay is one pre-check plus one execution per snippet; a batch of slow
#: geometry is legitimately longer than any single execution. The budget scales
#: with the snippet count and is capped so a runaway loop still ends.
_MAX_PRECHECK_TIMEOUT = 600


@dataclass(frozen=True)
class ReplaySnippet:
    """One code block, and where in the transcript it came from."""

    message_index: int
    block_index: int
    code: str


@dataclass
class ReplayOutcome:
    """What happened, in the order it happened.

    ``results[j]`` is the execution result of ``snippets[j]``; the list stops at
    the first failure, so a shorter list means later snippets never ran.
    """

    precheck_ok: bool
    error: str = ""
    results: list = field(default_factory=list)

    @property
    def snippets_run(self) -> int:
        return len(self.results)

    @property
    def failed_index(self) -> int | None:
        """Index into ``snippets`` of the failure, or None when all succeeded."""
        for index, result in enumerate(self.results):
            if not result.success:
                return index
        return None

    @property
    def ok(self) -> bool:
        return self.precheck_ok and self.failed_index is None


def parse_ref(url: str):
    """``replay:<message_index>:<block_index>`` -> ``(message, block)``, or None.

    Kept here rather than in the widget so the anchor format is testable
    without Qt: the link is rendered in HTML and decoded on click, and a
    silent mismatch between the two would make the button do nothing.
    """
    if not url.startswith("replay:"):
        return None
    try:
        _, message_part, block_part = url.split(":", 2)
        return int(message_part), int(block_part)
    except ValueError:
        return None


def _message_text(content) -> str:
    """Plain text of a message's content (``str`` or a list of blocks)."""
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") for block in content
            if block.get("type") == "text")
    return content or ""


def _compilable(code: str) -> bool:
    """Whether *code* runs as a top-level module exactly as written.

    A transcript also contains illustrative fragments — the API examples a
    model puts inside prose are often indented under a list item. They are not
    part of what built the document, and running them would fail at the first
    line (``IndentationError``), stopping a replay before the snippets that
    matter. Snippets are replayed only when they compile as they stand.
    """
    try:
        compile(code, "<replay>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def collect_snippets(messages, message_index: int, block_index: int) -> list:
    """Every executable Python block up to and including
    ``messages[message_index]``'s ``block_index``-th block, in transcript order.

    Returns ``[]`` when the reference no longer resolves (a stale link after
    compaction, a target message that is not an assistant message with that
    many Python blocks, or a target block that is illustrative rather than
    runnable) — replay follows what the transcript *now* says, never a guessed
    position.
    """
    if not 0 <= message_index < len(messages):
        return []
    target = messages[message_index]
    if target.get("role") != "assistant":
        return []
    target_blocks = extract_code_blocks(_message_text(target.get("content", "")))
    if not 0 <= block_index < len(target_blocks):
        return []
    if not _compilable(target_blocks[block_index]):
        return []

    snippets = []
    for index, message in enumerate(messages[: message_index + 1]):
        if message.get("role") != "assistant":
            continue
        blocks = extract_code_blocks(_message_text(message.get("content", "")))
        last = block_index if index == message_index else len(blocks) - 1
        for position in range(last + 1):
            code = blocks[position]
            if _compilable(code):
                snippets.append(ReplaySnippet(index, position, code))
    return snippets


def build_batch(snippets) -> str:
    """The snippets as one script, for the headless pre-check.

    Comments between snippets keep the transcript position visible in a
    traceback without changing what the code does.
    """
    if not snippets:
        return ""
    parts = []
    total = len(snippets)
    for number, snippet in enumerate(snippets, 1):
        parts.append(
            f"# ---- replay snippet {number}/{total} "
            f"(message {snippet.message_index}, block {snippet.block_index}) ----")
        parts.append(snippet.code.rstrip())
    return "\n\n".join(parts) + "\n"


def describe_snippets(snippets) -> str:
    """A one-line-per-snippet listing for the confirmation dialog."""
    lines = []
    for number, snippet in enumerate(snippets, 1):
        first = next(
            (line.strip() for line in snippet.code.splitlines() if line.strip()),
            "")
        if len(first) > 100:
            first = first[:97] + "..."
        lines.append(
            f"{number}. message {snippet.message_index}, "
            f"block {snippet.block_index}: {len(snippet.code)} B — {first}")
    return "\n".join(lines)


def _precheck_budget(count: int, timeout: int | None) -> int:
    base = timeout if timeout else _configured_timeout()
    return min(_MAX_PRECHECK_TIMEOUT, base * max(1, count))


def precheck(snippets, timeout: int | None = None,
             document_path: str | None = None):
    """Run the whole batch in a headless FreeCAD once. Returns ``(safe, error)``.

    One batch rather than one pre-check per snippet: later snippets depend on
    earlier state (``App.ActiveDocument``, objects the first snippet created),
    so testing them in isolation would reject code that runs fine in sequence.
    """
    if not snippets:
        return True, ""
    return _sandbox_test(
        build_batch(snippets),
        timeout=_precheck_budget(len(snippets), timeout),
        document_path=document_path,
    )


def run_replay(snippets, timeout: int | None = None) -> ReplayOutcome:
    """Pre-check the batch, then execute the snippets in order in the live session.

    The pre-check runs against a copy of the active document when there is one,
    so the batch sees the same base state the live run will — including a
    document that was never saved. Execution stops at the first failing snippet:
    later code was written against the state the failure left behind, and
    running it anyway is how a half-built model gets corrupted.
    """
    if not snippets:
        return ReplayOutcome(precheck_ok=True)

    document_copy = None
    try:
        document_copy = _sandbox_document_copy(get_synced_active_document())
    except Exception as e:
        return ReplayOutcome(
            precheck_ok=False,
            error=f"Replay pre-check: could not copy the current document: {e}",
        )
    try:
        safe, error = precheck(
            snippets, timeout=timeout, document_path=document_copy)
    finally:
        if document_copy:
            try:
                os.unlink(document_copy)
            except OSError:
                pass
    if not safe:
        return ReplayOutcome(precheck_ok=False, error=error)

    results = []
    for snippet in snippets:
        result = execute_code(snippet.code, timeout=timeout, sandbox=False)
        results.append(result)
        if not result.success:
            break
    return ReplayOutcome(precheck_ok=True, results=results)
