import os
import sys
import asyncio
import ssl
import websockets
import json

import google.generativeai as genai

# --- Import AICP messages helpers ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
AICP_CORE_DIR = os.path.join(REPO_ROOT, "aicp-core")

if AICP_CORE_DIR not in sys.path:
    sys.path.append(AICP_CORE_DIR)

from aicp.messages import (
    make_hello,
    parse_frame,
    is_accept,
    make_request,
)

# --- TLS cert paths for this client/agent ---
CERT_FILE = os.path.join(BASE_DIR, "../../certs/agents/thermostat.cert.pem")
KEY_FILE  = os.path.join(BASE_DIR, "../../certs/agents/thermostat.key.pem")
CA_FILE   = os.path.join(BASE_DIR, "../../certs/ca/ca.cert.pem")

# --- Gemini setup (reads GEMINI_API_KEY from env) ---
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# Use env override so you can plug in the model name that worked from list_models()
GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL", "models/gemini-2.5-flash")
gemini_model = genai.GenerativeModel(GEMINI_MODEL_NAME)

# --- Tool contracts (principled arg requirements) ---

TOOL_CONTRACTS = {
    "get_capabilities": {
        "required": [],
        "optional": [],
    },
    "get_time": {
        "required": [],
        "optional": [],
    },
    "create_reservation": {
        "required": ["name", "party_size", "datetime"],
        "optional": ["notes"],
        "field_help": {
            "name": "Name of the person for the reservation (e.g., Michael Kim).",
            "party_size": "Number of people (integer, e.g., 2).",
            "datetime": "Start time in ISO-8601 (e.g., 2025-12-01T14:00:00Z).",
            "notes": "Optional notes or preferences (e.g., window seat).",
        },
    },
}


def complete_args_for_tool(tool_name: str, args: dict, user_text: str) -> dict:
    """
    Check args against TOOL_CONTRACTS. For any missing required field,
    ask the user interactively and fill it in.

    This keeps AICP payloads valid without hard-coding demo logic.
    """
    contract = TOOL_CONTRACTS.get(tool_name)
    if not contract:
        return args or {}

    args = dict(args or {})
    required = contract.get("required", [])
    field_help = contract.get("field_help", {})

    if required:
        print(f"\nValidating arguments for tool '{tool_name}'...")

    for field in required:
        if args.get(field) in (None, ""):
            help_text = field_help.get(field, "")
            if help_text:
                print(f"- Missing required field '{field}': {help_text}")
            else:
                print(f"- Missing required field '{field}'")

            user_val = input(f"Please enter value for '{field}': ").strip()

            if field == "party_size":
                try:
                    user_val = int(user_val)
                except ValueError:
                    print("Could not parse integer; defaulting party_size=2")
                    user_val = 2

            args[field] = user_val

    # Optional: offer to add notes if supported
    if "notes" in contract.get("optional", []) and "notes" not in args:
        maybe = input("Do you want to add notes? (press Enter to skip): ").strip()
        if maybe:
            args["notes"] = maybe

    if required:
        print("\nFinal arguments for tool call:")
        print(json.dumps(args, indent=2))

    return args


def decide_tool_and_args(user_text: str, capabilities: dict) -> tuple[str, dict]:
    """
    Use Gemini to select a tool + args based on:
      - user's natural language request
      - AICP capability document (tools list)
      - explicit tool contracts (required fields)
    """

    tools = capabilities.get("tools", [])
    if not tools:
        return "", {}

    # Minimal tool info for the model
    tool_brief = [
        {
            "name": t.get("name"),
            "description": t.get("description"),
            "input_schema": t.get("input_schema"),
        }
        for t in tools
    ]

    # Describe contracts explicitly so Gemini knows the required fields
    contract_desc_lines = []
    for name, spec in TOOL_CONTRACTS.items():
        req = spec.get("required", [])
        opt = spec.get("optional", [])
        contract_desc_lines.append(
            f"- {name}: required={req or []}, optional={opt or []}"
        )
    contract_desc = "\n".join(contract_desc_lines)

    system_prompt = (
        "You are an AI agent that can call ONE tool from a tool list using a protocol called AICP.\n"
        "Each tool has a strict argument contract.\n"
        "Tool contracts:\n"
        f"{contract_desc}\n\n"
        "Your job:\n"
        "1. Choose EXACTLY ONE tool that best matches the user's request.\n"
        "2. Construct the JSON args object for that tool, following the contract.\n\n"
        "You MUST respond with ONLY a JSON object of the form:\n"
        "{\n"
        '  \"tool\": \"<tool_name>\",\n'
        '  \"args\": { ... }\n'
        "}\n"
        "Rules:\n"
        "- Do NOT explain your reasoning.\n"
        "- Do NOT include any extra text outside the JSON.\n"
        "- args MUST be a valid JSON object.\n"
        "- If user text lacks some required detail (e.g., name), you may guess reasonable defaults\n"
        "  but keep fields present and properly typed according to the contract.\n"
    )

    user_payload = {
        "user_request": user_text,
        "available_tools": tool_brief,
    }

    prompt = system_prompt + "\n\nINPUT:\n" + json.dumps(user_payload, indent=2)

    try:
        response = gemini_model.generate_content(prompt)
    except Exception as e:
        print("Gemini call failed:", repr(e))
        return "", {}

    text = (response.text or "").strip()

    # Strip ```json fences if Gemini adds them
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()

    try:
        data = json.loads(text)
    except Exception as e:
        print("Gemini returned invalid JSON:", e)
        print("Raw model output was:\n", text)
        return "", {}

    tool_name = data.get("tool", "")
    args = data.get("args", {}) or {}

    # Complete missing required fields by asking the user interactively
    args = complete_args_for_tool(tool_name, args, user_text)

    return tool_name, args


async def main():
    # SSL context: verify server + send client cert (mTLS)
    ssl_ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    ssl_ctx.load_cert_chain(certfile=CERT_FILE, keyfile=KEY_FILE)
    ssl_ctx.load_verify_locations(CA_FILE)

    async with websockets.connect(
        "wss://controller.local:8765",
        ssl=ssl_ctx,
        ping_interval=None,  # keep interactive session alive
        ping_timeout=None,
    ) as ws:
        # 1) HELLO
        hello = make_hello(
            agent_id="agent://user-agent-1",
            session_id="uuid-user-session-1",
        )
        await ws.send(json.dumps(hello))
        print("Client: sent HELLO")

        # 2) ACCEPT
        raw_accept = await ws.recv()
        print("Client: received ACCEPT:", raw_accept)
        accept = parse_frame(raw_accept)

        if not is_accept(accept):
            print("Client: did not receive ACCEPT, aborting")
            return

        print("Client: handshake complete")
        session_id = accept.get("session_id")

        # 3) get_capabilities
        caps_req = make_request(
            tool="get_capabilities",
            args={},
            session_id=session_id,
        )
        await ws.send(json.dumps(caps_req))
        print("Client: sent get_capabilities request")

        raw_caps_resp = await ws.recv()
        caps_resp = parse_frame(raw_caps_resp)

        if caps_resp.get("type") != "response":
            print("Client: unexpected frame type for capabilities")
            return

        status = caps_resp.get("status", {})
        if status.get("code") != "OK":
            print("Client: get_capabilities failed:", status)
            return

        caps = caps_resp.get("result", {})
        print("\n=== Discovered Agent Capabilities ===")
        print("agent_id      :", caps.get("agent_id"))
        print("display_name  :", caps.get("display_name"))
        print("transports    :", caps.get("transports"))
        print("formats       :", caps.get("formats"))

        tools = caps.get("tools", [])
        print("\nTools exposed by this agent:")
        for t in tools:
            print(f"  - {t.get('name')}: {t.get('description')}")

        events = caps.get("events", [])
        print("\nEvents exposed by this agent:")
        for e in events:
            print(f"  - {e.get('name')}: {e.get('description')}")

        # 4) Human talks to THIS AI agent
        print("\n==============================")
        user_text = input("You (natural language to your AI agent): ")

        # 5) Gemini decides tool + args (then we complete missing fields interactively)
        tool_name, args = decide_tool_and_args(user_text, caps)

        print("\nAI selected tool:", tool_name)
        print("AI selected args:", json.dumps(args, indent=2))

        if not tool_name:
            print("AI agent could not decide on a tool. Exiting.")
            return

        # 6) Send AICP request
        req = make_request(
            tool=tool_name,
            args=args,
            session_id=session_id,
        )
        await ws.send(json.dumps(req))
        print(f"Client: sent tool_call → {tool_name}")

        # 7) Receive response
        raw_resp = await ws.recv()
        resp = parse_frame(raw_resp)

        if resp.get("type") != "response":
            print("Client: unexpected frame type for tool response")
            return

        print("\n=== AICP Response ===")
        print("Status:", resp.get("status"))
        print("Result:", json.dumps(resp.get("result", {}), indent=2))


if __name__ == "__main__":
    asyncio.run(main())










