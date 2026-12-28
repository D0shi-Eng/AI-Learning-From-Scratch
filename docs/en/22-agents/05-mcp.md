<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/05-mcp.md) · [Previous: Planning and self-correction](../22-agents/04-planning.md) · [Next: Multi-agent systems](../22-agents/06-multi-agent.md)
<!-- /nav -->

# MCP

## What you will learn

- The problem the Model Context Protocol (MCP) solves: a tool written once that works with every application.
- The basic MCP messages: JSON-RPC, `tools/list`, `tools/call`, and the two kinds of error.
- Building a small MCP server following the 2026-07-28 revision of the specification, and a client that talks to it.

## The problem

You wrote a tool that searches your company's database. You want to use it from the coding assistant, from the chat application, and from an internal agent. Each application has its own way of defining and calling tools. Do you write the tool three times? With ten applications and twenty tools, it becomes 200 different connections. This is an old problem in software, and its known solution: a shared protocol.

## An everyday example

The USB port: before it, every device had its own connector: one for the printer, another for the mouse, a third for the camera. After it, any device works with any computer, because both sides speak the same language. MCP tries to be the "USB" of tools: a server exposes tools, and any client that understands the protocol uses them.

## The idea in a picture

```mermaid
flowchart LR
    A1["Coding assistant"] --> P(("MCP"))
    A2["Chat application"] --> P
    A3["Internal agent"] --> P
    P --> S1["Server: database"]
    P --> S2["Server: files"]
    P --> S3["Server: calendar"]
```

## Explanation

**The parties.** The "host" is an application a person uses, such as a coding assistant. Inside it, an MCP "client" connects to an MCP "server". The server is a small program exposing capabilities: tools the model calls, resources it reads (files, records), and ready-made prompt templates. Transport is either stdin/stdout for a local server, one JSON message per line, or HTTP for a remote server.

**JSON-RPC.** Every message is a JSON object with `"jsonrpc": "2.0"`, an `id` number linking the answer to the request, a `method` name, and `params`. The answer contains `result` on success or `error` with a code and message. Two basic methods for tools: `tools/list` returns the list of tools, each with a name, a description and an `inputSchema` in JSON Schema format; and `tools/call` calls a tool by its name and `arguments`, returning `content`, a list of parts (text or image), and `isError`.

**The two kinds of error.** The specification separates them clearly. A "protocol error": the request itself is wrong, such as an unknown tool; a JSON-RPC error comes back with a code such as `-32602`. An "execution error": the tool exists but the input is wrong or the operation failed; a normal result comes back with `isError: true` and a text explaining the error. The second is given to the model so it can correct itself, just as we did in the previous two lessons.

**The version in every request.** In the 2026-07-28 revision, every request carries the protocol version and client information in `_meta`, and the server serves each request independently, without a session. Revisions up to 2025-11-25 started with an `initialize` handshake. If the client asks for a version the server does not support, an error comes back with code `-32022` and a list of supported versions, and the client retries with a common version. The protocol evolves fast, so always read the current specification before building.

**Security.** An MCP server is code that runs with your privileges. Installing a server from an unknown source is like installing any unknown program. The specification requires servers to validate every input and control access. And a tool's description is itself text the model reads, so it may contain malicious instructions (module 24).

## Work it out by hand

Ten applications and twenty tools. Without a shared protocol: each application needs a connection to each tool, i.e. $10 \times 20 = 200$ connections. With MCP: each application writes one client, and each tool one server, i.e. $10 + 20 = 30$. And adding a new application costs one connection instead of twenty.

## Try it in code

```python
import inspect
import json
from labs.toolkit import Tools, calculate

VERSION = "2026-07-28"
JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array"}
tools = Tools()
tools.register(calculate)

@tools.register
def days_in_month(year: int, month: int) -> int:
    """Return the number of days in a month."""
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1 to 12, got {month}")
    return [31, 29 if year % 4 == 0 and (year % 100 or year % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]

def input_schema(function):
    parameters = inspect.signature(function).parameters
    return {"type": "object", "properties": {n: {"type": JSON_TYPES[p.annotation]} for n, p in parameters.items()},
            "required": list(parameters)}

def handle(line):
    """server: a JSON line in, a JSON line out, no session"""
    request = json.loads(line)
    reply = {"jsonrpc": "2.0", "id": request["id"]}
    params = request.get("params", {})
    asked = params.get("_meta", {}).get("io.modelcontextprotocol/protocolVersion")
    if asked != VERSION:
        reply["error"] = {"code": -32022, "message": "Unsupported protocol version", "data": {"supported": [VERSION], "requested": asked}}
    elif request["method"] == "tools/list":
        reply["result"] = {"resultType": "complete", "tools": [
            {"name": n, "description": f.__doc__.strip().split("\n")[0], "inputSchema": input_schema(f)} for n, f in tools.functions.items()]}
    elif request["method"] == "tools/call":
        if params["name"] not in tools.functions:
            reply["error"] = {"code": -32602, "message": f"Unknown tool: {params['name']}"}     # a protocol error
        else:
            outcome = tools.call({"tool": params["name"], "args": params.get("arguments", {})})
            text = str(outcome["result"]) if outcome["ok"] else outcome["error"]
            reply["result"] = {"resultType": "complete", "content": [{"type": "text", "text": text}], "isError": not outcome["ok"]}   # an execution error is a result the model reads
    else:
        reply["error"] = {"code": -32601, "message": f"Method not found: {request['method']}"}
    return json.dumps(reply)

counter = iter(range(1, 100))

def send(method, params=None, version=VERSION):
    meta = {"io.modelcontextprotocol/protocolVersion": version, "io.modelcontextprotocol/clientInfo": {"name": "lesson-client", "version": "1.0"}}
    line = json.dumps({"jsonrpc": "2.0", "id": next(counter), "method": method, "params": {**(params or {}), "_meta": meta}})
    return json.loads(handle(line))                                 # in reality: the line goes to the server's stdin and the answer is read from stdout

listing = send("tools/list")["result"]["tools"]
print("tools/list ->", [t["name"] for t in listing])
print("schema of days_in_month:", json.dumps(listing[1]["inputSchema"]))
for name, arguments in [("days_in_month", {"year": 2028, "month": 2}), ("days_in_month", {"year": 2028, "month": 13}),
                        ("calculate", {"expression": "2 ** 10"}), ("send_email", {"to": "x"})]:
    answer = send("tools/call", {"name": name, "arguments": arguments})
    shown = answer.get("result") or answer.get("error")
    print(f"tools/call {name} {arguments} ->", json.dumps(shown))
print("old client ->", json.dumps(send("tools/list", version="2024-11-05")["error"]))
```

```text
tools/list -> ['calculate', 'days_in_month']
schema of days_in_month: {"type": "object", "properties": {"year": {"type": "integer"}, "month": {"type": "integer"}}, "required": ["year", "month"]}
tools/call days_in_month {'year': 2028, 'month': 2} -> {"resultType": "complete", "content": [{"type": "text", "text": "29"}], "isError": false}
tools/call days_in_month {'year': 2028, 'month': 13} -> {"resultType": "complete", "content": [{"type": "text", "text": "ValueError: month must be 1 to 12, got 13"}], "isError": true}
tools/call calculate {'expression': '2 ** 10'} -> {"resultType": "complete", "content": [{"type": "text", "text": "1024"}], "isError": false}
tools/call send_email {'to': 'x'} -> {"code": -32602, "message": "Unknown tool: send_email"}
old client -> {"code": -32022, "message": "Unsupported protocol version", "data": {"supported": ["2026-07-28"], "requested": "2024-11-05"}}
```

The server returned its two tools with each one's schema in JSON Schema format, extracted from the function itself. The correct call returned a text result with `isError: false`. Month 13 returned a result with `isError: true` and a clear message the model can correct from. The unknown tool returned a protocol error with code `-32602`. And the old client received `-32022` with the supported version. All of this from one function, `handle`: a JSON line in, a line out. This is the protocol's simplicity, and the reason it spread.

## Common mistakes

- **Confusing the two kinds of error.** An input error is a result with `isError`, not a protocol error; otherwise the model usually does not see it.
- **Installing servers from unknown sources.** A server is code running with your privileges.
- **Trusting a tool's description.** It may contain malicious instructions for the model.
- **Relying on an old revision of the specification.** The protocol changes; read the current one.
- **Tools exposing more than needed.** A file server does not need access to the whole disk.

## Exercises

**1.** Five applications and eight tools. How many connections without a shared protocol, and how many with MCP?

<details>
<summary>Solution</summary>

$5 \times 8 = 40$ without a protocol, and $5 + 8 = 13$ with MCP.

</details>

**2.** A search tool failed because the external service does not respond. Which kind of error do you return?

<details>
<summary>Solution</summary>

An execution error: a result with `isError: true` and a text explaining the failure, so the model can decide to retry or take another route.

</details>

**3.** What is the purpose of `id` in JSON-RPC messages?

<details>
<summary>Solution</summary>

It links each answer to its request, so the client can work with several requests at once without mixing them up.

</details>

## Summary

- MCP is a shared protocol: a tool written once works with every client.
- JSON-RPC messages, `tools/list` for schemas, and `tools/call` for calling.
- A protocol error for a wrong request, and `isError` for an execution error the model fixes.
- In the 2026-07-28 revision every request carries its version in `_meta`; always read the current specification.

## References

1. Model Context Protocol, [Specification, revision 2026-07-28: Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
2. Model Context Protocol, [Specification, revision 2026-07-28: Versioning and compatibility](https://modelcontextprotocol.io/specification/2026-07-28/basic/lifecycle)
3. JSON-RPC Working Group, [JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/05-mcp.md) · [Previous: Planning and self-correction](../22-agents/04-planning.md) · [Next: Multi-agent systems](../22-agents/06-multi-agent.md)
<!-- /nav -->
