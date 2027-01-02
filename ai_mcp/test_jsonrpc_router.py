"""Unit tests for the JSON-RPC 2.0 / MCP tool router."""

from __future__ import annotations

import json

import pytest

from ai_mcp.jsonrpc_router import (
    ErrorCode,
    JsonRpcError,
    JsonRpcRouter,
    validate_against_schema,
)


def _make_router() -> JsonRpcRouter:
    router = JsonRpcRouter(server_name="test-mcp", server_version="1.2.3")

    @router.tool(
        name="add",
        description="Add two integers.",
        input_schema={
            "type": "object",
            "properties": {
                "a": {"type": "integer", "minimum": -100, "maximum": 100},
                "b": {"type": "integer", "minimum": -100, "maximum": 100},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        },
    )
    def add_tool(args: dict) -> dict:
        return {"sum": args["a"] + args["b"]}

    @router.tool(
        name="tag_item",
        description="Tag an item with strict metadata.",
        input_schema={
            "type": "object",
            "properties": {
                "label": {"type": "string", "minLength": 2, "maxLength": 16, "pattern": r"^[a-z0-9-]+$"},
                "priority": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 10},
                "mode": {"type": "string", "enum": ["fast", "safe"]},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 3,
                },
                "note": {"type": ["string", "null"]},
            },
            "required": ["label", "mode"],
            "additionalProperties": False,
        },
    )
    def tag_tool(args: dict) -> str:
        return f"tagged:{args['label']}:{args['mode']}"

    return router


def test_initialize_ping_and_tools_list():
    router = _make_router()

    init_resp = router.dispatch({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp == {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "test-mcp", "version": "1.2.3"},
        },
    }

    ping_resp = router.dispatch({"jsonrpc": "2.0", "id": "p-1", "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": "p-1", "result": {}}

    list_resp = router.dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert [t["name"] for t in list_resp["result"]["tools"]] == ["add", "tag_item"]
    assert list_resp["result"]["tools"][0]["inputSchema"]["required"] == ["a", "b"]


def test_tools_call_success_and_mcp_content_normalization():
    router = _make_router()

    resp = router.dispatch(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "add", "arguments": {"a": 12, "b": 30}},
        }
    )
    assert resp["result"] == {
        "content": [{"type": "text", "text": '{"sum": 42}'}],
        "isError": False,
    }

    str_resp = router.dispatch(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "tag_item",
                "arguments": {
                    "label": "build-1",
                    "mode": "safe",
                    "priority": 5.5,
                    "tags": ["ci"],
                    "note": None,
                },
            },
        }
    )
    assert str_resp["result"] == {
        "content": [{"type": "text", "text": "tagged:build-1:safe"}],
        "isError": False,
    }


def test_parse_error_and_invalid_request_variants():
    router = _make_router()

    bad_json = router.dispatch("{not-json")
    assert bad_json["id"] is None
    assert bad_json["error"]["code"] == ErrorCode.PARSE_ERROR

    bad_utf8 = router.dispatch(b"\xff\xfe")
    assert bad_utf8["error"]["code"] == ErrorCode.PARSE_ERROR

    for payload in (
        "null",
        123,
        [],
        {"jsonrpc": "1.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "id": True, "method": "ping"},
        {"jsonrpc": "2.0", "id": 1, "method": ""},
        {"jsonrpc": "2.0", "id": 1, "method": "rpc.discover"},
        {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": "invalid"},
        {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": None},
    ):
        resp = router.dispatch(payload)
        assert resp["error"]["code"] == ErrorCode.INVALID_REQUEST


def test_method_not_found_and_null_id_returns_response():
    router = _make_router()

    resp = router.dispatch({"jsonrpc": "2.0", "id": None, "method": "does/not/exist"})
    assert resp == {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": ErrorCode.METHOD_NOT_FOUND, "message": "Method not found: does/not/exist"},
    }


def test_schema_validation_rejects_bool_as_int_and_invalid_fields():
    router = _make_router()

    # Python bool is a subclass of int; validator must reject True for integer/number.
    bool_resp = router.dispatch(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {"name": "add", "arguments": {"a": True, "b": 2}},
        }
    )
    assert bool_resp["error"]["code"] == ErrorCode.INVALID_PARAMS
    assert any("integer" in msg for msg in bool_resp["error"]["data"]["errors"])

    # Missing required, pattern mismatch, additionalProperties violation, and array bounds
    bad_tag = router.dispatch(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "tag_item",
                "arguments": {
                    "label": "BAD!",
                    "mode": "turbo",
                    "priority": 10,
                    "tags": [],
                    "extra": 1,
                },
            },
        }
    )
    assert bad_tag["error"]["code"] == ErrorCode.INVALID_PARAMS
    errors = bad_tag["error"]["data"]["errors"]
    assert len(errors) >= 4

    # Unknown tool in tools/call -> INVALID_PARAMS
    unknown_tool = router.dispatch(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {"name": "missing_tool"},
        }
    )
    assert unknown_tool["error"]["code"] == ErrorCode.INVALID_PARAMS

    # Non-finite float rejected for number type
    nan_errors = validate_against_schema({"x": float("nan")}, {"type": "object", "properties": {"x": {"type": "number"}}})
    assert len(nan_errors) == 1

    # Enum must not conflate 1 with True
    enum_errors = validate_against_schema(True, {"enum": [1, 2]})
    assert len(enum_errors) == 1


def test_tool_exception_and_internal_error_handling():
    router = _make_router()

    @router.tool("explode", "Raises unexpected runtime error.", {"type": "object"})
    def explode(_args: dict) -> dict:
        raise RuntimeError("boom")

    @router.tool("custom_rpc_err", "Raises structured JsonRpcError.", {"type": "object"})
    def custom_err(_args: dict) -> dict:
        raise JsonRpcError(ErrorCode.INVALID_PARAMS, "bad domain input", data={"field": "x"})

    router.register_method("broken_method", lambda _params: (_ for _ in ()).throw(ValueError("oops")))

    r1 = router.dispatch(
        {"jsonrpc": "2.0", "id": 30, "method": "tools/call", "params": {"name": "explode"}}
    )
    assert r1["error"]["code"] == ErrorCode.TOOL_EXECUTION_ERROR
    assert r1["error"]["data"] == {"detail": "boom"}

    r2 = router.dispatch(
        {"jsonrpc": "2.0", "id": 31, "method": "tools/call", "params": {"name": "custom_rpc_err"}}
    )
    assert r2["error"] == {
        "code": ErrorCode.INVALID_PARAMS,
        "message": "bad domain input",
        "data": {"field": "x"},
    }

    r3 = router.dispatch({"jsonrpc": "2.0", "id": 32, "method": "broken_method"})
    assert r3["error"]["code"] == ErrorCode.INTERNAL_ERROR


def test_notifications_and_batch_dispatch():
    router = _make_router()
    seen: list[str] = []
    router.register_method("record", lambda p: seen.append(p["msg"]) or {"ok": True})

    # Single notification produces None (no response)
    assert router.dispatch_json(json.dumps({"jsonrpc": "2.0", "method": "record", "params": {"msg": "n1"}})) is None
    assert seen == ["n1"]

    # Batch mixing requests, notifications, and invalid items
    raw_batch = json.dumps(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "ping"},
            {"jsonrpc": "2.0", "method": "record", "params": {"msg": "n2"}},
            {"jsonrpc": "2.0", "id": 2, "method": "unknown"},
            42,
        ]
    )
    batch_out = json.loads(router.dispatch_json(raw_batch) or "[]")
    assert len(batch_out) == 3
    assert batch_out[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert batch_out[1]["id"] == 2 and batch_out[1]["error"]["code"] == ErrorCode.METHOD_NOT_FOUND
    assert batch_out[2]["error"]["code"] == ErrorCode.INVALID_REQUEST
    assert seen == ["n1", "n2"]

    # Batch of only notifications returns None
    only_notifications = json.dumps(
        [
            {"jsonrpc": "2.0", "method": "record", "params": {"msg": "n3"}},
            {"jsonrpc": "2.0", "method": "ping"},
        ]
    )
    assert router.dispatch_json(only_notifications) is None
    assert seen == ["n1", "n2", "n3"]


def test_registration_guards_and_raw_mcp_content_passthrough():
    router = _make_router()

    with pytest.raises(ValueError, match="already registered"):
        router.register_tool("add", "dup", {"type": "object"}, lambda a: a)

    with pytest.raises(ValueError, match="non-empty"):
        router.register_method("   ", lambda p: p)

    @router.tool("passthrough", "Returns explicit MCP content.", {"type": "object"})
    def passthrough(_args: dict) -> dict:
        return {"content": [{"type": "text", "text": "custom"}], "isError": True}

    resp = router.dispatch(
        {"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "passthrough"}}
    )
    assert resp["result"] == {"content": [{"type": "text", "text": "custom"}], "isError": True}
