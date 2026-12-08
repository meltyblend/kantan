"""Unit tests for SSE streaming VLM client, conversational prompts, and StreamToolFilter."""

import json
from typing import Any

import httpx
import pytest

from kantan.inference.client import OpenAICompatibleVLMClient
from kantan.inference.prompts import (
    CONVERSATIONAL_SYSTEM_PROMPT,
    LOCKED_SYSTEM_PROMPT,
    StreamToolFilter,
    extract_tool_call,
    parse_action_response,
)
from kantan.types import ActionType

# ---------------------------------------------------------------------------
# OpenAICompatibleVLMClient.stream_chat tests
# ---------------------------------------------------------------------------


def _sse_bytes(events: list[str]) -> bytes:
    """Encode raw SSE data payloads into a valid text/event-stream byte sequence."""
    return "".join(f"data: {event}\n\n" for event in events).encode("utf-8")


def test_stream_chat_multi_chunk_sse_and_usage() -> None:
    """Multi-chunk SSE stream invokes on_token incrementally and records token usage."""
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)

        sse_body = (
            b": keep-alive\n\n"
            + _sse_bytes(
                [
                    json.dumps({"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
                    json.dumps({"choices": [{"delta": {"content": "Hello"}}]}),
                    json.dumps(
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": [
                                            {"type": "text", "text": ", "},
                                            {"type": "text", "text": "Kantan"},
                                        ]
                                    }
                                }
                            ]
                        }
                    ),
                    json.dumps({"choices": [{"delta": {"content": "!"}}]}),
                    json.dumps(
                        {
                            "choices": [],
                            "usage": {"prompt_tokens": 128, "completion_tokens": 17},
                        }
                    ),
                    "[DONE]",
                ]
            )
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=sse_body,
        )

    client = OpenAICompatibleVLMClient(
        base_url="http://127.0.0.1:8080/v1",
        model="qwen2.5-vl:7b",
        transport=httpx.MockTransport(handler),
    )
    tokens: list[str] = []
    try:
        text, telemetry = client.stream_chat(
            messages=[{"role": "user", "content": "hi"}],
            on_token=tokens.append,
            temperature=0.3,
            max_tokens=1024,
        )
    finally:
        client.close()

    assert text == "Hello, Kantan!"
    assert tokens == ["Hello", ", Kantan", "!"]
    assert telemetry.prompt_tokens == 128
    assert telemetry.completion_tokens == 17
    assert telemetry.latency_ms >= 0.0

    assert len(seen_payloads) == 1
    assert seen_payloads[0]["model"] == "qwen2.5-vl:7b"
    assert seen_payloads[0]["stream"] is True
    assert seen_payloads[0]["stream_options"] == {"include_usage": True}
    assert seen_payloads[0]["temperature"] == 0.3
    assert seen_payloads[0]["max_tokens"] == 1024


def test_stream_chat_retries_without_stream_options_on_400() -> None:
    """HTTP 400 when stream_options is sent triggers clean retry without stream_options."""
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "stream_options" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unknown parameter: stream_options"}},
            )
        sse_body = _sse_bytes(
            [
                json.dumps({"choices": [{"delta": {"content": "Recovered "}}]}),
                json.dumps(
                    {
                        "choices": [{"delta": {"content": "cleanly."}}],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 9},
                    }
                ),
                "[DONE]",
            ]
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body,
        )

    client = OpenAICompatibleVLMClient(
        base_url="http://127.0.0.1:11434/v1",
        model="gemma3:4b",
        transport=httpx.MockTransport(handler),
    )
    tokens: list[str] = []
    try:
        text, telemetry = client.stream_chat(
            messages=[{"role": "user", "content": "test retry"}],
            on_token=tokens.append,
        )
    finally:
        client.close()

    assert len(seen_payloads) == 2
    assert "stream_options" in seen_payloads[0]
    assert "stream_options" not in seen_payloads[1]
    assert seen_payloads[1]["stream"] is True
    assert text == "Recovered cleanly."
    assert tokens == ["Recovered ", "cleanly."]
    assert telemetry.prompt_tokens == 42
    assert telemetry.completion_tokens == 9


def test_stream_chat_falls_back_on_non_sse_json_response() -> None:
    """Server returning application/json invokes on_token once and parses usage cleanly."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Plain JSON reply."}}],
                "usage": {"prompt_tokens": 64, "completion_tokens": 11},
            },
        )

    client = OpenAICompatibleVLMClient(
        base_url="http://127.0.0.1:8080/v1",
        model="local-vlm",
        transport=httpx.MockTransport(handler),
    )
    tokens: list[str] = []
    try:
        text, telemetry = client.stream_chat(
            messages=[{"role": "user", "content": "hello"}],
            on_token=tokens.append,
        )
    finally:
        client.close()

    assert text == "Plain JSON reply."
    assert tokens == ["Plain JSON reply."]
    assert telemetry.prompt_tokens == 64
    assert telemetry.completion_tokens == 11


def test_stream_chat_raises_on_persistent_http_error() -> None:
    """Non-recoverable HTTP errors raise httpx.HTTPStatusError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server crashed"})

    client = OpenAICompatibleVLMClient(
        base_url="http://127.0.0.1:8080/v1",
        model="local-vlm",
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(httpx.HTTPStatusError):
            client.stream_chat(messages=[{"role": "user", "content": "boom"}])
    finally:
        client.close()


def test_propose_action_backward_compatible() -> None:
    """Existing propose_action and parse_action_response remain intact."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "READ_FILE",
                                    "args": {"path": "README.md"},
                                    "rationale": "Read README",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 15},
            },
        )

    client = OpenAICompatibleVLMClient(
        base_url="http://127.0.0.1:8080/v1",
        model="local-vlm",
        transport=httpx.MockTransport(handler),
    )
    try:
        action, telemetry = client.propose_action(messages=[{"role": "user", "content": "read"}])
    finally:
        client.close()

    assert action.action == ActionType.READ_FILE
    assert action.args == {"path": "README.md"}
    assert telemetry.prompt_tokens == 50
    assert telemetry.completion_tokens == 15
    assert "LOCKED" not in LOCKED_SYSTEM_PROMPT
    assert parse_action_response('{"action": "WAIT", "args": {"seconds": 1}}').action == (
        ActionType.WAIT
    )


# ---------------------------------------------------------------------------
# CONVERSATIONAL_SYSTEM_PROMPT & extract_tool_call tests
# ---------------------------------------------------------------------------


def test_conversational_system_prompt_covers_all_required_actions() -> None:
    """Conversational prompt is static and documents every required action and rule."""
    expected_tokens = [
        "```tool",
        "<untrusted_observation>",
        "READ_FILE",
        "EDIT_FILE",
        "WRITE_FILE",
        "DELETE_FILE",
        "LIST_DIR",
        "RUN_COMMAND",
        "CAPTURE_SCREEN",
        "BROWSER_NAVIGATE",
        "BROWSER_CLICK",
        "BROWSER_TYPE",
        "BROWSER_EXTRACT",
        "BROWSER_CLOSE",
        "OS_CLICK",
        "OS_DOUBLE_CLICK",
        "OS_RIGHT_CLICK",
        "OS_MOVE",
        "OS_SCROLL",
        "OS_TYPE",
        "OS_HOTKEY",
        "WAIT",
        "ASK_USER",
        "TASK_COMPLETE",
    ]
    for token in expected_tokens:
        assert token in CONVERSATIONAL_SYSTEM_PROMPT


def test_extract_tool_call_pure_markdown_greeting() -> None:
    """Pure conversational Markdown returns (text, None) without raising."""
    prose, action = extract_tool_call("  Hey! How can I help?  ")
    assert prose == "Hey! How can I help?"
    assert action is None


def test_extract_tool_call_prose_with_tool_fence() -> None:
    """Lead-in prose + ```tool block extracts ProposedAction and preserves prose."""
    raw = (
        "I'll read README.md to check the project setup.\n\n"
        "```tool\n"
        '{"action": "READ_FILE", "args": {"path": "README.md"}, "rationale": "Inspect README"}\n'
        "```\n"
    )
    prose, action = extract_tool_call(raw)
    assert prose == "I'll read README.md to check the project setup."
    assert action is not None
    assert action.action == ActionType.READ_FILE
    assert action.args == {"path": "README.md"}
    assert action.rationale == "Inspect README"


def test_extract_tool_call_prose_with_json_fence_action() -> None:
    """Fenced ```json block containing a valid ProposedAction is extracted cleanly."""
    raw = (
        "Listing files first.\n"
        "```json\n"
        '{"action": "LIST_DIR", "args": {"path": "."}}\n'
        "```"
    )
    prose, action = extract_tool_call(raw)
    assert prose == "Listing files first."
    assert action is not None
    assert action.action == ActionType.LIST_DIR
    assert action.args == {"path": "."}


def test_extract_tool_call_ignores_regular_python_and_json_code_blocks() -> None:
    """Ordinary Markdown code blocks (python or non-action json) are NOT treated as tools."""
    python_msg = 'Here is a snippet:\n```python\nprint("hi")\n```'
    prose_py, action_py = extract_tool_call(python_msg)
    assert prose_py == python_msg
    assert action_py is None

    json_msg = 'Example config:\n```json\n{"host": "127.0.0.1", "port": 8080}\n```'
    prose_json, action_json = extract_tool_call(json_msg)
    assert prose_json == json_msg
    assert action_json is None


def test_extract_tool_call_bare_json_and_control_actions() -> None:
    """Bare JSON tool calls (including EDIT_FILE, TASK_COMPLETE, ASK_USER) parse cleanly."""
    bare_edit = json.dumps(
        {
            "action": "EDIT_FILE",
            "args": {"path": "src/app.py", "old_text": "foo", "new_text": "bar"},
            "rationale": "Rename symbol",
        }
    )
    prose, action = extract_tool_call(bare_edit)
    assert prose == ""
    assert action is not None
    assert action.action == ActionType.EDIT_FILE
    assert action.args == {"path": "src/app.py", "old_text": "foo", "new_text": "bar"}

    prose_done, action_done = extract_tool_call(
        '{"action": "TASK_COMPLETE", "args": {"summary": "Finished updating app.py"}}'
    )
    assert prose_done == ""
    assert action_done is not None
    assert action_done.action == ActionType.TASK_COMPLETE
    assert action_done.args == {"summary": "Finished updating app.py"}

    prose_ask, action_ask = extract_tool_call(
        '{"action": "ASK_USER", "args": {"question": "Which branch should I target?"}}'
    )
    assert prose_ask == ""
    assert action_ask is not None
    assert action_ask.action == ActionType.ASK_USER
    assert action_ask.args == {"question": "Which branch should I target?"}


def test_extract_tool_call_malformed_json_never_crashes() -> None:
    """Malformed JSON or unknown actions inside ```tool``` safely fall back to (raw_text, None)."""
    malformed = 'Let me check.\n```tool\n{"action": "READ_FILE", "args": {broken}\n```'
    prose, action = extract_tool_call(malformed)
    assert prose == malformed.strip()
    assert action is None

    unknown_action = '```tool\n{"action": "LAUNCH_MISSILES", "args": {}}\n```'
    prose2, action2 = extract_tool_call(unknown_action)
    assert prose2 == unknown_action.strip()
    assert action2 is None


def test_extract_tool_call_handles_embedded_backticks_in_write_file() -> None:
    """A WRITE_FILE tool block containing triple backticks inside JSON content parses cleanly."""
    payload = json.dumps(
        {
            "action": "WRITE_FILE",
            "args": {
                "path": "guide.md",
                "content": "Example:\n```python\nprint(1)\n```\n",
            },
        }
    )
    raw = f"Writing guide.md now.\n```tool\n{payload}\n```"
    prose, action = extract_tool_call(raw)
    assert prose == "Writing guide.md now."
    assert action is not None
    assert action.action == ActionType.WRITE_FILE
    assert action.args["path"] == "guide.md"
    assert "```python" in action.args["content"]


# ---------------------------------------------------------------------------
# StreamToolFilter tests
# ---------------------------------------------------------------------------


def _run_filter(chunks: list[str]) -> tuple[StreamToolFilter, list[str]]:
    emitted: list[str] = []
    flt = StreamToolFilter(on_prose=emitted.append)
    for chunk in chunks:
        flt.feed(chunk)
    flt.finish()
    return flt, emitted


def test_stream_filter_streams_prose_incrementally_and_suppresses_tool_1char_splits() -> None:
    """1-char chunks across ```tool``` stream preceding prose live and suppress tool JSON."""
    raw = (
        "Let me inspect README.md.\n"
        "```tool\n"
        '{"action": "READ_FILE", "args": {"path": "README.md"}}\n'
        "```\n"
    )
    emitted: list[str] = []
    flt = StreamToolFilter(on_prose=emitted.append)

    # Feed character-by-character and confirm prose streams BEFORE finish()
    for ch in raw:
        flt.feed(ch)
    assert "".join(emitted) == "Let me inspect README.md.\n"
    flt.finish()

    assert flt.suppressed_tool is True
    assert flt.emitted_text == "Let me inspect README.md.\n"
    assert "".join(emitted) == flt.emitted_text
    assert "READ_FILE" not in flt.emitted_text
    assert "```tool" not in flt.emitted_text


def test_stream_filter_suppresses_tool_block_with_multi_char_chunks() -> None:
    """Multi-char chunks with prose before a ```tool block suppress only the tool block."""
    chunks = [
        "Checking directory ",
        "contents now.\n\n``",
        "`tool\n{\"action\": \"LIST_DIR\", ",
        "\"args\": {\"path\": \".\"}}\n``",
        "`\n",
    ]
    flt, emitted = _run_filter(chunks)
    assert flt.suppressed_tool is True
    assert flt.emitted_text == "Checking directory contents now.\n\n"
    assert "".join(emitted) == flt.emitted_text


def test_stream_filter_suppresses_json_fence_containing_action() -> None:
    """```json blocks containing \"action\" are suppressed while prose passes through."""
    raw = (
        "I'll run tests.\n"
        "```json\n"
        '{"action": "RUN_COMMAND", "args": {"command": "pytest"}}\n'
        "```\n"
    )
    for chunks in ([raw], list(raw)):
        flt, emitted = _run_filter(chunks)
        assert flt.suppressed_tool is True
        assert flt.emitted_text == "I'll run tests.\n"
        assert "".join(emitted) == flt.emitted_text


def test_stream_filter_passes_regular_python_and_json_code_blocks_through() -> None:
    """Regular ```python and non-tool ```json Markdown code blocks stream intact."""
    python_md = 'Try this:\n```python\nprint(1)\n```\nHope that helps!'
    for chunks in ([python_md], list(python_md)):
        flt, emitted = _run_filter(chunks)
        assert flt.suppressed_tool is False
        assert flt.emitted_text == python_md
        assert "".join(emitted) == python_md

    json_md = 'Here is the settings file:\n```json\n{"theme": "dark", "port": 8080}\n```'
    for chunks in ([json_md], list(json_md)):
        flt, emitted = _run_filter(chunks)
        assert flt.suppressed_tool is False
        assert flt.emitted_text == json_md
        assert "".join(emitted) == json_md


def test_stream_filter_suppresses_bare_json_tool_call() -> None:
    """Bare JSON tool calls starting with {\"action\": ...} are suppressed cleanly."""
    bare = '{"action": "EDIT_FILE", "args": {"path": "a.py", "old_text": "1", "new_text": "2"}}'
    for chunks in ([bare], list(bare), ["  \n", '{"thought": "fix", ', '"action": "WAIT"}']):
        flt, emitted = _run_filter(chunks)
        assert flt.suppressed_tool is True
        assert flt.emitted_text == ""
        assert emitted == []


def test_stream_filter_passes_non_tool_brace_text_and_inline_backticks() -> None:
    """Prose starting with '{' (non-tool) and inline backticks pass through untouched."""
    for sample in (
        "{not json} just prose",
        '{"name": "kantan", "version": "0.1.0"}',
        "Use `tool` or ``inline`` backticks freely.",
    ):
        for chunks in ([sample], list(sample)):
            flt, emitted = _run_filter(chunks)
            assert flt.suppressed_tool is False
            assert flt.emitted_text == sample
            assert "".join(emitted) == sample


def test_stream_filter_handles_embedded_backticks_in_suppressed_tool_json() -> None:
    """Triple backticks inside a JSON string inside ```tool do not terminate suppression early."""
    payload = json.dumps(
        {
            "action": "WRITE_FILE",
            "args": {"path": "doc.md", "content": "```python\nprint(1)\n```"},
        }
    )
    raw = f"Saving doc.md.\n```tool\n{payload}\n```\n"
    for chunks in ([raw], list(raw)):
        flt, _ = _run_filter(chunks)
        assert flt.suppressed_tool is True
        assert flt.emitted_text == "Saving doc.md.\n"
