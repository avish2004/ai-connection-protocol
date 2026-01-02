import json
import uuid
from datetime import datetime, timezone

PROTOCOL_VERSION = "1.0"


# ---------- Basic helpers ----------

def parse_frame(raw: str) -> dict:
    """Parse a JSON-encoded AICP frame."""
    return json.loads(raw)


def is_hello(frame: dict) -> bool:
    return frame.get("type") == "control" and frame.get("subtype") == "hello"


def is_accept(frame: dict) -> bool:
    return frame.get("type") == "control" and frame.get("subtype") == "accept"


def is_request(frame: dict, tool: str | None = None) -> bool:
    if frame.get("type") != "request":
        return False
    if tool is None:
        return True
    return frame.get("tool") == tool


# ---------- Control frames ----------

def make_hello(agent_id: str,
               session_id: str | None = None,
               features: dict | None = None) -> dict:
    if session_id is None:
        session_id = f"session-{uuid.uuid4()}"
    if features is None:
        features = {
            "transports": ["websocket"],
            "formats": ["json"],
        }
    return {
        "type": "control",
        "subtype": "hello",
        "versions": [PROTOCOL_VERSION],
        "agent_id": agent_id,
        "session_id": session_id,
        "features": features,
    }


def make_accept(agent_id: str,
                session_id: str,
                capability_uri: str | None = None,
                version: str = PROTOCOL_VERSION) -> dict:
    frame = {
        "type": "control",
        "subtype": "accept",
        "version": version,
        "agent_id": agent_id,
        "session_id": session_id,
    }
    if capability_uri:
        frame["capability_uri"] = capability_uri
    return frame


# ---------- Request / Response frames ----------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def make_request(tool: str,
                 args: dict,
                 session_id: str,
                 correlation_id: str | None = None) -> dict:
    """
    Simple tool_call request.
    We reuse 'id' as the correlation_id for this tiny demo.
    """
    if correlation_id is None:
        correlation_id = str(uuid.uuid4())

    return {
        "type": "request",
        "id": correlation_id,
        "session_id": session_id,
        "timestamp": _now_iso(),
        "correlation_id": None,
        "kind": "tool_call",
        "tool": tool,
        "args": args,
    }


def make_response_ok(session_id: str,
                     correlation_id: str,
                     result: dict) -> dict:
    return {
        "type": "response",
        "id": str(uuid.uuid4()),
        "session_id": session_id,
        "timestamp": _now_iso(),
        "correlation_id": correlation_id,
        "status": {
            "code": "OK",
            "http_equiv": 200,
            "message": "OK",
        },
        "result": result,
    }


