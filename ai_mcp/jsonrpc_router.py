"""Minimal JSON-RPC 2.0 and MCP tool router using the Python standard library.

Provides strict JSON-RPC 2.0 request/batch/notification framing, a pure-Python
typed JSON Schema validator (supporting object/array nesting, numeric bounds,
string patterns, enums, and union types without ``bool``/``int`` confusion),
and an MCP-compatible tool registry (``initialize``, ``ping``, ``tools/list``,
``tools/call``) with structured JSON-RPC error codes.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable


class ErrorCode(IntEnum):
    """Standard JSON-RPC 2.0 and server-defined MCP error codes."""

    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603
    TOOL_EXECUTION_ERROR = -32000


class JsonRpcError(Exception):
    """Structured error mapped directly to a JSON-RPC 2.0 error object."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = message
        self.data = data

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.data is not None:
            payload["data"] = self.data
        return payload


def make_result_response(request_id: str | int | None, result: Any) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 success response object."""
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": result,
    }


def make_error_response(
    request_id: str | int | None,
    code: int,
    message: str,
    data: Any = None,
) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 error response object."""
    error: dict[str, Any] = {"code": int(code), "message": message}
    if data is not None:
        error["data"] = data
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": error,
    }


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "null":
        return value is None
    raise ValueError(f"Unsupported schema type: {expected_type!r}")


def _exact_enum_match(value: Any, choices: list[Any] | tuple[Any, ...]) -> bool:
    for choice in choices:
        # Avoid Python's bool/int equality (True == 1, False == 0).
        if isinstance(value, bool) != isinstance(choice, bool):
            continue
        if value == choice:
            return True
    return False


def validate_against_schema(
    value: Any,
    schema: dict[str, Any],
    path: str = "$",
) -> list[str]:
    """Validate ``value`` against a JSON Schema subset and return error strings."""
    if not isinstance(schema, dict):
        raise TypeError("schema must be a dict")

    errors: list[str] = []

    if "type" in schema:
        raw_types = schema["type"]
        allowed_types = [raw_types] if isinstance(raw_types, str) else list(raw_types)
        if not any(_matches_json_type(value, t) for t in allowed_types):
            expected = " | ".join(allowed_types)
            errors.append(f"{path}: expected type {expected}, got {type(value).__name__}")
            return errors

    if "enum" in schema and not _exact_enum_match(value, schema["enum"]):
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append(f"{path}: string does not match pattern {schema['pattern']!r}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: item count {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: item count {len(value)} > maxItems {schema['maxItems']}")
        if "items" in schema and isinstance(schema["items"], dict):
            item_schema = schema["items"]
            for idx, item in enumerate(value):
                errors.extend(validate_against_schema(item, item_schema, f"{path}[{idx}]"))

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        for req_key in required:
            if req_key not in value:
                errors.append(f"{path}.{req_key}: missing required property")

        additional = schema.get("additionalProperties", True)
        for key, item_val in value.items():
            if not isinstance(key, str):
                errors.append(f"{path}: object keys must be strings")
                continue
            if key in properties:
                errors.extend(validate_against_schema(item_val, properties[key], f"{path}.{key}"))
            elif additional is False:
                errors.append(f"{path}.{key}: additional property not allowed")
            elif isinstance(additional, dict):
                errors.extend(validate_against_schema(item_val, additional, f"{path}.{key}"))

    return errors


def validate_params(value: Any, schema: dict[str, Any]) -> None:
    """Validate ``value`` against ``schema`` or raise :class:`JsonRpcError`."""
    errors = validate_against_schema(value, schema)
    if errors:
        raise JsonRpcError(
            ErrorCode.INVALID_PARAMS,
            "Invalid params",
            data={"errors": errors},
        )


@dataclass(frozen=True)
class ToolSpec:
    """Registered MCP tool descriptor and execution handler."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]

    def to_mcp_descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


@dataclass(frozen=True)
class _MethodEntry:
    handler: Callable[[Any], Any]
    params_schema: dict[str, Any] | None = None


_TOOLS_CALL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "arguments": {"type": "object"},
    },
    "required": ["name"],
    "additionalProperties": False,
}


def _normalize_tool_result(raw: Any) -> dict[str, Any]:
    """Normalize a Python tool return value into an MCP tool result payload."""
    if isinstance(raw, dict) and isinstance(raw.get("content"), list):
        return {
            "content": raw["content"],
            "isError": bool(raw.get("isError", False)),
        }
    text = raw if isinstance(raw, str) else json.dumps(raw, sort_keys=True)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": False,
    }


def _is_valid_request_id(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    return isinstance(value, (str, int))


class JsonRpcRouter:
    """Minimal JSON-RPC 2.0 router with built-in MCP tool lifecycle methods."""

    def __init__(
        self,
        server_name: str = "engineering-lab-mcp",
        server_version: str = "0.1.0",
        protocol_version: str = "2024-11-05",
    ) -> None:
        self.server_name = server_name
        self.server_version = server_version
        self.protocol_version = protocol_version
        self._methods: dict[str, _MethodEntry] = {}
        self._tools: dict[str, ToolSpec] = {}
        self._register_builtin_methods()

    def _register_builtin_methods(self) -> None:
        self.register_method("initialize", self._handle_initialize)
        self.register_method("ping", self._handle_ping)
        self.register_method("tools/list", self._handle_tools_list)
        self.register_method(
            "tools/call",
            self._handle_tools_call,
            params_schema=_TOOLS_CALL_SCHEMA,
        )

    def register_method(
        self,
        method: str,
        handler: Callable[[Any], Any],
        params_schema: dict[str, Any] | None = None,
    ) -> None:
        """Register a JSON-RPC method handler with optional schema validation."""
        if not isinstance(method, str) or not method.strip():
            raise ValueError("method must be a non-empty string")
        self._methods[method] = _MethodEntry(handler=handler, params_schema=params_schema)

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[[dict[str, Any]], Any],
        overwrite: bool = False,
    ) -> ToolSpec:
        """Register an MCP tool exposed via ``tools/list`` and ``tools/call``."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool name must be a non-empty string")
        if not isinstance(input_schema, dict):
            raise TypeError("input_schema must be a dict")
        if not overwrite and name in self._tools:
            raise ValueError(f"Tool {name!r} is already registered")
        spec = ToolSpec(
            name=name,
            description=description,
            input_schema=input_schema,
            handler=handler,
        )
        self._tools[name] = spec
        return spec

    def tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        overwrite: bool = False,
    ) -> Callable[[Callable[[dict[str, Any]], Any]], Callable[[dict[str, Any]], Any]]:
        """Decorator registering a function as an MCP tool."""

        def decorator(fn: Callable[[dict[str, Any]], Any]) -> Callable[[dict[str, Any]], Any]:
            self.register_tool(
                name=name,
                description=description,
                input_schema=input_schema,
                handler=fn,
                overwrite=overwrite,
            )
            return fn

        return decorator

    def _handle_initialize(self, params: Any) -> dict[str, Any]:
        if params is not None and not isinstance(params, dict):
            raise JsonRpcError(ErrorCode.INVALID_PARAMS, "initialize params must be an object")
        return {
            "protocolVersion": self.protocol_version,
            "capabilities": {"tools": {}},
            "serverInfo": {
                "name": self.server_name,
                "version": self.server_version,
            },
        }

    def _handle_ping(self, params: Any) -> dict[str, Any]:
        return {}

    def _handle_tools_list(self, params: Any) -> dict[str, Any]:
        if params is not None and not isinstance(params, dict):
            raise JsonRpcError(ErrorCode.INVALID_PARAMS, "tools/list params must be an object")
        tools = [self._tools[name].to_mcp_descriptor() for name in sorted(self._tools)]
        return {"tools": tools}

    def _handle_tools_call(self, params: Any) -> dict[str, Any]:
        tool_name = params["name"]
        if tool_name not in self._tools:
            raise JsonRpcError(
                ErrorCode.INVALID_PARAMS,
                f"Unknown tool: {tool_name!r}",
            )
        spec = self._tools[tool_name]
        arguments = params.get("arguments", {})
        validate_params(arguments, spec.input_schema)
        try:
            raw_result = spec.handler(arguments)
        except JsonRpcError:
            raise
        except Exception as exc:
            raise JsonRpcError(
                ErrorCode.TOOL_EXECUTION_ERROR,
                f"Tool {tool_name!r} execution failed",
                data={"detail": str(exc)},
            ) from exc
        return _normalize_tool_result(raw_result)

    def _dispatch_single(self, request: Any) -> dict[str, Any] | None:
        if not isinstance(request, dict):
            return make_error_response(None, ErrorCode.INVALID_REQUEST, "Invalid Request")

        has_id = "id" in request
        raw_id = request.get("id")
        if has_id and not _is_valid_request_id(raw_id):
            return make_error_response(None, ErrorCode.INVALID_REQUEST, "Invalid Request id")

        request_id = raw_id if has_id else None

        def maybe_error(code: int, message: str, data: Any = None) -> dict[str, Any] | None:
            if not has_id:
                return None
            return make_error_response(request_id, code, message, data=data)

        if request.get("jsonrpc") != "2.0":
            return maybe_error(ErrorCode.INVALID_REQUEST, "jsonrpc must be '2.0'")

        method = request.get("method")
        if not isinstance(method, str) or not method.strip() or method.startswith("rpc."):
            return maybe_error(ErrorCode.INVALID_REQUEST, "Invalid method")

        has_params = "params" in request
        params = request.get("params")
        if has_params and not isinstance(params, (dict, list)):
            return maybe_error(
                ErrorCode.INVALID_REQUEST,
                "params must be an object or array when present",
            )

        entry = self._methods.get(method)
        if entry is None:
            return maybe_error(ErrorCode.METHOD_NOT_FOUND, f"Method not found: {method}")

        try:
            if entry.params_schema is not None:
                validate_params(params if has_params else {}, entry.params_schema)
            result = entry.handler(params if has_params else None)
        except JsonRpcError as err:
            return maybe_error(err.code, err.message, data=err.data)
        except Exception:
            return maybe_error(ErrorCode.INTERNAL_ERROR, "Internal error")

        if not has_id:
            return None
        return make_result_response(request_id, result)

    def dispatch(self, payload: str | bytes | dict[str, Any] | list[Any]) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Validate and route a decoded object, batch list, or raw JSON string/bytes."""
        data: Any = payload
        if isinstance(payload, (str, bytes)):
            try:
                data = json.loads(payload)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                return make_error_response(
                    None,
                    ErrorCode.PARSE_ERROR,
                    "Parse error",
                    data={"detail": str(exc)},
                )

        if isinstance(data, list):
            if not data:
                return make_error_response(None, ErrorCode.INVALID_REQUEST, "Empty batch request")
            responses = [resp for item in data if (resp := self._dispatch_single(item)) is not None]
            return responses if responses else None

        return self._dispatch_single(data)

    def dispatch_json(self, raw: str | bytes) -> str | None:
        """Parse raw JSON-RPC input, dispatch it, and return serialized JSON or ``None``."""
        response = self.dispatch(raw)
        if response is None:
            return None
        return json.dumps(response)
