
#!/usr/bin/env python3
import asyncio
import ssl
import json
import uuid
import os
from datetime import datetime

import websockets
import google.generativeai as genai


# ============================
#  Base Directory
# ============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CERT_FILE = os.path.join(BASE_DIR, "../../certs/agents/controller.cert.pem")
KEY_FILE  = os.path.join(BASE_DIR, "../../certs/agents/controller.key.pem")
CA_FILE   = os.path.join(BASE_DIR, "../../certs/ca/ca.cert.pem")

CAPABILITIES_PATH = os.path.join(BASE_DIR, "capabilities.json")


# ============================
#  Gemini Configuration
# ============================

genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
GEMINI_BIZ_MODEL = os.environ.get("GEMINI_BIZ_MODEL", "models/gemini-2.5-flash")
biz_model = genai.GenerativeModel(GEMINI_BIZ_MODEL)

# In-memory reservation DB
reservations = []


# ============================
#  Load capabilities.json
# ============================

def load_capabilities():
    with open(CAPABILITIES_PATH, "r") as f:
        return json.load(f)

CAPS = load_capabilities()
print(f"Loaded capabilities from {CAPABILITIES_PATH}")


# ============================
#  Gemini Business Logic
# ============================

def biz_ai_decide_reservation(request_args, all_reservations):
    """
    The business-side AI (Gemini) decides whether to ACCEPT or DENY
    a reservation request.
    """
    system_prompt = (
        "You are the business-side AI for a reservation service. "
        "Your job is to decide whether an incoming reservation request "
        "should be ACCEPTED or DENIED.\n\n"
        "Consider:\n"
        "- missing fields\n"
        "- unreasonable party size (>12)\n"
        "- opening hours (11:00–22:00)\n"
        "- overbooked timeslots\n\n"
        "Respond ONLY with JSON:\n"
        "{ \"decision\": \"ACCEPT\" | \"DENY\", \"reason\": \"text\" }"
    )

    payload = {
        "request_args": request_args,
        "all_reservations": all_reservations,
    }

    prompt = system_prompt + "\n\nINPUT:\n" + json.dumps(payload, indent=2)

    try:
        resp = biz_model.generate_content(prompt)
        text = (resp.text or "").strip()

        # Remove ```json``` fences if Gemini uses them
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()

        data = json.loads(text)
        decision = data.get("decision", "DENY").upper()
        reason = data.get("reason", "No reason provided.")

        return decision, reason

    except Exception as e:
        print(f"[Gemini ERROR] {e}")
        return "DENY", f"Business AI error: {e}"


# ============================
#  Helpers
# ============================

def make_status(code, http_equiv, message):
    return {"code": code, "http_equiv": http_equiv, "message": message}


# ============================
#  Tool Handlers
# ============================

async def handle_get_capabilities(args):
    return make_status("OK", 200, "OK"), CAPS


async def handle_get_time(args):
    now = datetime.utcnow().isoformat() + "Z"
    return make_status("OK", 200, "OK"), {"time": now}


async def handle_create_reservation(args):
    required = ["name", "party_size", "datetime"]
    missing = [k for k in required if k not in args]

    if missing:
        return make_status(
            "INVALID_ARGUMENT", 400,
            f"Missing required fields: {', '.join(missing)}"
        ), {}

    decision, reason = biz_ai_decide_reservation(args, reservations)

    if decision == "ACCEPT":
        res_id = f"resv-{len(reservations)+1}"
        entry = {"reservation_id": res_id, "args": args, "status": "CONFIRMED"}
        reservations.append(entry)

        return (
            make_status("OK", 200, "OK"),
            {"reservation_id": res_id, "status": "CONFIRMED"}
        )

    else:
        return (
            make_status("POLICY_DENIED", 403, reason),
            {}
        )


TOOL_MAP = {
    "get_capabilities": handle_get_capabilities,
    "get_time": handle_get_time,
    "create_reservation": handle_create_reservation,
}


# ============================
#  AICP Connection Handler
# ============================

async def handle_connection(websocket):
    peer_cert = websocket.transport.get_extra_info("peercert")
    print("Client cert:", peer_cert)

    # --- Expect HELLO ---
    raw = await websocket.recv()
    print("Server raw message:", raw)
    hello = json.loads(raw)

    if hello.get("type") != "control" or hello.get("subtype") != "hello":
        await websocket.close()
        return

    print(f"Server: received HELLO from {hello.get('agent_id')}")

    # --- Send ACCEPT ---
    accept = {
        "type": "control",
        "subtype": "accept",
        "version": "1.0",
        "agent_id": "agent://controller-1",
        "session_id": hello["session_id"],
        "capability_uri": "https://example.com/aicp/capabilities/controller-1",
    }
    await websocket.send(json.dumps(accept))
    print("Server: sent ACCEPT")

    # --- Tool calls ---
    async for raw in websocket:
        print("\nServer raw message:", raw)
        frame = json.loads(raw)

        if frame.get("type") == "request" and frame.get("kind") == "tool_call":
            tool = frame.get("tool")
            args = frame.get("args", {})
            print(f"Server: received request for tool={tool}")

            handler = TOOL_MAP.get(tool)
            if handler is None:
                status = make_status("NOT_FOUND", 404, "Unknown tool")
                result = {}
            else:
                status, result = await handler(args)

            response = {
                "type": "response",
                "id": str(uuid.uuid4()),
                "session_id": frame["session_id"],
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "correlation_id": frame["id"],
                "status": status,
                "result": result,
            }

            await websocket.send(json.dumps(response))
            print(f"Server: sent response for tool={tool}")

    print("Server: connection closed.")


# ============================
#  MAIN
# ============================

async def main():
    ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ssl_ctx.load_cert_chain(CERT_FILE, KEY_FILE)
    ssl_ctx.load_verify_locations(CA_FILE)
    ssl_ctx.verify_mode = ssl.CERT_REQUIRED

    async with websockets.serve(
        handle_connection,
        "0.0.0.0",
        8765,
        ssl=ssl_ctx,
    ):
        print("Business AI Agent listening on wss://controller.local:8765")
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    asyncio.run(main())


