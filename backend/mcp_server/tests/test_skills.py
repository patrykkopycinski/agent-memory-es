"""skills.py: the MCP skills extension, served over real stdio.

Why subprocess + the SDK's own client: the stock in-process helpers (`mcp.call_tool`) never pass
through the session or the dispatcher, and both are where this extension does its work. The two
regressions these tests exist for are invisible in-process: the stock dispatcher dropping every
request once the union is widened, and a default server that advertises something it cannot serve.

Run: cd backend && python -m pytest mcp_server/tests/test_skills.py
"""
import asyncio
import contextlib
import hashlib
import json
import os
import pathlib
import sys

import mcp.types as t
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.message import SessionMessage

from mcp_server import skills
from mcp_server.server import build_server, make_server_from_env

HERE = pathlib.Path(__file__).resolve().parents[1]          # backend/mcp_server
BACKEND = HERE.parent
KEY = "ame_SECRETKEY_0123456789"


# --- no flag: the server must be exactly what it was ------------------------------------------------------

def test_flag_off_by_default_and_on_only_for_true_values():
    assert skills.skills_enabled({}) is False
    assert skills.skills_enabled({"MCP_SKILLS": ""}) is False
    assert skills.skills_enabled({"MCP_SKILLS": "0"}) is False
    assert skills.skills_enabled({"MCP_SKILLS": "1"}) is True
    assert skills.skills_enabled({"MCP_SKILLS": "TRUE"}) is True


def test_flag_off_leaves_the_low_level_server_class_alone():
    mcp = make_server_from_env({"AMES_API_KEY": KEY})
    assert type(mcp._mcp_server).__name__ == "Server"
    assert not [k for k in mcp._mcp_server.request_handlers if "Skill" in k.__name__]


def test_flag_off_advertises_no_extension_and_refuses_skills():
    async def go():
        async with _server({}) as s:
            caps = (await s.initialize()).capabilities.model_dump(by_alias=True, exclude_none=True)
            assert caps.get("extensions") is None
            reply = await _raw(s, "skills/list", {}, 1)
            assert isinstance(reply, t.JSONRPCError) and reply.error.code == -32602
    asyncio.run(go())


# --- flag on: wire shape ---------------------------------------------------------------------------

def test_flag_on_adds_handlers_and_the_resource():
    mcp = make_server_from_env({"AMES_API_KEY": KEY, "MCP_SKILLS": "1"})
    low = mcp._mcp_server
    assert type(low).__name__ == "SkillsServer"
    assert skills.SkillListRequest in low.request_handlers
    assert skills.SkillGetRequest in low.request_handlers
    uris = [str(r.uri) for r in asyncio.run(mcp.list_resources())]   # AnyUrl, not str
    assert skills.SKILL_URI in uris


def test_skill_document_is_frontmatter_plus_rules():
    text = skills.skill_text()
    name, body = text.split("---\n")[1], text.split("---\n", 2)[2]
    assert name.startswith("name: ") and "description: " in name
    for must in ("memory_recall", "memory_retain", "1-50", "ALLOW_WRITE", "private"):
        assert must in body, must
    # the skill must not promise a parameter the tool does not have
    assert "tags" not in body.lower()


def test_entry_digest_is_the_digest_of_the_served_bytes():
    entry = skills.skill_entry()
    raw = skills.skill_text().encode("utf-8")
    assert entry["resources"] == [{
        "uri": skills.SKILL_URI,
        "digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
    }]
    assert entry["frontmatter"]["name"] == skills.SKILL_NAME


def test_skills_list_and_get_over_stdio_with_matching_resource():
    async def go():
        async with _server({"MCP_SKILLS": "1"}) as s:
            caps = (await s.initialize()).capabilities.model_dump(by_alias=True, exclude_none=True)
            assert caps.get("extensions") == {skills.SKILLS_EXTENSION: {}}

            listed = await _raw(s, "skills/list", {}, 2)
            assert isinstance(listed, t.JSONRPCResponse)
            assert listed.result["ttlMs"] == 0 and listed.result["cacheScope"] == "private"
            [entry] = listed.result["skills"]
            assert entry == skills.skill_entry()

            got = await _raw(s, "skills/get", {"uri": skills.SKILL_URI}, 3)
            assert isinstance(got, t.JSONRPCResponse) and got.result["skill"] == entry

            res = await s.read_resource(skills.SKILL_URI)
            served = res.contents[0].text.encode("utf-8")
            assert res.contents[0].mimeType == "text/markdown"
            # a client refuses the skill on a digest mismatch, so this is the contract
            assert "sha256:" + hashlib.sha256(served).hexdigest() == entry["resources"][0]["digest"]
            assert len(served) == entry["resources"][0]["size"]
    asyncio.run(go())


# --- the two regressions ----------------------------------------------------------------------------

def test_stock_tools_still_answer_once_the_union_is_widened():
    """The stock dispatcher drops every request after widening; tools/list and tools/call must survive."""
    async def go():
        async with _server({"MCP_SKILLS": "1"}) as s:
            await s.initialize()
            await _raw(s, "skills/list", {}, 2)
            names = [x.name for x in (await s.list_tools()).tools]
            assert "memory_recall" in names
            assert "memory_retain" not in names          # ALLOW_WRITE unset
    asyncio.run(go())


def test_unknown_method_is_still_refused_and_the_server_survives():
    async def go():
        async with _server({"MCP_SKILLS": "1"}) as s:
            await s.initialize()
            bad = await _raw(s, "widgets/list", {}, 4)
            assert isinstance(bad, t.JSONRPCError) and bad.error.code == -32602
            unknown = await _raw(s, "skills/get", {"uri": "skill://agent-memory-es/nope/SKILL.md"}, 5)
            assert isinstance(unknown, t.JSONRPCError)
            # still serving after both
            ok = await _raw(s, "skills/list", {}, 6)
            assert isinstance(ok, t.JSONRPCResponse) and len(ok.result["skills"]) == 1
    asyncio.run(go())


def test_write_flag_still_governs_retain_with_skills_on():
    mcp = make_server_from_env({"AMES_API_KEY": KEY, "MCP_SKILLS": "1", "ALLOW_WRITE": "1"})
    assert "memory_retain" in [x.name for x in asyncio.run(mcp.list_tools())]


# --- the second transport: streamable-http ------------------------------------------------------------
# The HTTP path does not call `run` from FastMCP; the session manager is handed the low-level server and
# calls its `run`. A fix that wrapped only FastMCP's stdio entry would pass every test above and refuse
# skills over HTTP while still advertising them.

def _http_server(extra_env, port):
    """The worktree's own server on 127.0.0.1:<port> in a daemon thread (no network beyond loopback)."""
    import threading
    import mcp_server.server as server_mod
    env = {"AMES_API_KEY": KEY, "AMES_URL": "http://127.0.0.1:9", **extra_env}
    mcp = server_mod.make_server_from_env(env, host="127.0.0.1", port=port)
    threading.Thread(target=lambda: mcp.run(transport="streamable-http"), daemon=True).start()
    return mcp


@contextlib.asynccontextmanager
async def _http_session(port, headers=None):
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client
    headers = {"x-api-key": KEY} if headers is None else headers
    for _ in range(120):
        try:
            async with create_mcp_http_client(headers=headers) as http, \
                    streamable_http_client(f"http://127.0.0.1:{port}/mcp",
                                           http_client=http) as (read, write, _):
                async with ClientSession(read, write) as session:
                    yield session
            return
        except ExceptionGroup:
            await asyncio.sleep(0.05)
    raise RuntimeError("http server did not come up")


def test_http_with_flag_on_serves_skills_and_keeps_tools():
    import logging
    logging.getLogger("mcp.server.streamable_http_manager").setLevel(logging.WARNING)
    _http_server({"MCP_SKILLS": "1"}, 48741)
    async def go():
        async with _http_session(48741) as s:
            caps = (await s.initialize()).capabilities.model_dump(by_alias=True, exclude_none=True)
            assert caps.get("extensions") == {skills.SKILLS_EXTENSION: {}}
            listed = await _raw(s, "skills/list", {}, 2)
            assert isinstance(listed, t.JSONRPCResponse) and listed.result["skills"] == [skills.skill_entry()]
            got = await _raw(s, "skills/get", {"uri": skills.SKILL_URI}, 3)
            assert isinstance(got, t.JSONRPCResponse) and got.result["skill"]["uri"] == skills.SKILL_URI
            read = await _raw(s, "resources/read", {"uri": skills.SKILL_URI}, 4)
            assert read.result["contents"][0]["mimeType"] == "text/markdown"
            served = read.result["contents"][0]["text"].encode("utf-8")
            assert "sha256:" + hashlib.sha256(served).hexdigest() == skills.skill_entry()["resources"][0]["digest"]
            names = [x.name for x in (await s.list_tools()).tools]
            assert "memory_recall" in names
            unknown = await _raw(s, "skills/get", {"uri": "skill://agent-memory-es/nope/SKILL.md"}, 5)
            assert isinstance(unknown, t.JSONRPCError)
    asyncio.run(go())


def test_http_with_flag_off_refuses_skills_and_advertises_none():
    _http_server({}, 48742)
    async def go():
        async with _http_session(48742) as s:
            caps = (await s.initialize()).capabilities.model_dump(by_alias=True, exclude_none=True)
            assert caps.get("extensions") is None
            reply = await _raw(s, "skills/list", {}, 2)
            assert isinstance(reply, t.JSONRPCError) and reply.error.code == -32602
            assert "memory_recall" in [x.name for x in (await s.list_tools()).tools]
    asyncio.run(go())


# --- helpers -----------------------------------------------------------------------------------------

@contextlib.asynccontextmanager
async def _server(extra_env):
    """The real `python -m mcp_server` as a subprocess, driven over stdio by the SDK's own client.

    No network is needed: no test here calls a tool that reaches the backend.
    Entering the session does NOT send `initialize`: each test calls `await s.initialize()` first,
    or the server rightly refuses with "Received request before initialization was complete".
    """
    env = {k: v for k, v in os.environ.items() if k not in (skills.FLAG, "ALLOW_WRITE")}
    env.update({"AMES_API_KEY": KEY, "AMES_URL": "http://127.0.0.1:9", **extra_env})
    params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server"],
                                   cwd=str(BACKEND), env=env)
    with open(os.devnull, "w") as errlog:
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                yield session


async def _raw(session, method: str, params, id_: int):
    """Send one request the SDK's own client union does not know, and return that exact reply."""
    got, stock = [], session._handle_response

    async def tap(message):
        root = message.message.root
        if getattr(root, "id", None) == id_ and not isinstance(root, t.JSONRPCRequest):
            got.append(root)
            return
        return await stock(message)

    session._handle_response = tap
    request = {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}
    await session._write_stream.send(SessionMessage(t.JSONRPCMessage.model_validate(request)))
    for _ in range(400):
        if got:
            break
        await asyncio.sleep(0.025)
    session._handle_response = stock
    assert got, f"no reply to {method}"
    return got[0]
