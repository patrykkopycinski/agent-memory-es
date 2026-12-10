"""http_auth.py: the streamable-http listener refuses callers without the server's own key.

Run: cd backend && python -m pytest mcp_server/tests/test_http_auth.py
"""
import asyncio
import socket
import threading
import time

import httpx
import mcp.types as t
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from mcp_server import server as server_mod
from mcp_server.http_auth import key_ok

KEY = "ame_SECRETKEY_0123456789"
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "0"}}}
ACCEPT = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


def test_key_ok_schemes():
    assert key_ok({"x-api-key": KEY}, KEY)
    assert key_ok({"x-api-key": f"  {KEY} "}, KEY)
    assert key_ok({"authorization": f"Bearer {KEY}"}, KEY)
    assert key_ok({"authorization": f"bearer {KEY}"}, KEY)
    assert key_ok({"x-api-key": "wrong", "authorization": f"Bearer {KEY}"}, KEY)
    assert not key_ok({}, KEY)
    assert not key_ok({"x-api-key": KEY[:-1]}, KEY)
    assert not key_ok({"x-api-key": KEY + "x"}, KEY)
    assert not key_ok({"authorization": KEY}, KEY)            # no scheme
    assert not key_ok({"authorization": f"Basic {KEY}"}, KEY)
    assert not key_ok({"x-api-key": ""}, "")                  # an empty key never matches


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def port():
    p = _free_port()
    env = {"AMES_API_KEY": KEY, "AMES_URL": "http://127.0.0.1:9"}
    mcp = server_mod.make_server_from_env(env, host="127.0.0.1", port=p)
    threading.Thread(target=lambda: mcp.run(transport="streamable-http"), daemon=True).start()
    for _ in range(200):
        try:
            httpx.get(f"http://127.0.0.1:{p}/mcp", timeout=0.2)
            return p
        except httpx.TransportError:
            time.sleep(0.05)
    raise RuntimeError("http server did not come up")


@pytest.mark.parametrize("headers", [
    {},
    {"x-api-key": "wrong"},
    {"authorization": "Bearer wrong"},
    {"authorization": KEY},
])
def test_refused_without_the_key(port, headers):
    r = httpx.post(f"http://127.0.0.1:{port}/mcp", json=INIT, headers={**ACCEPT, **headers})
    assert r.status_code == 401
    assert KEY not in r.text


def test_tool_call_without_key_never_reaches_mcp(port):
    call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "memory_recall", "arguments": {"query": "x"}}}
    r = httpx.post(f"http://127.0.0.1:{port}/mcp", json=call, headers=ACCEPT)
    assert r.status_code == 401


@pytest.mark.parametrize("headers", [{"x-api-key": KEY}, {"authorization": f"Bearer {KEY}"}])
def test_accepted_with_the_key(port, headers):
    async def go():
        async with create_mcp_http_client(headers=headers) as http, \
                streamable_http_client(f"http://127.0.0.1:{port}/mcp", http_client=http) as (r, w, _):
            async with ClientSession(r, w) as s:
                await s.initialize()
                return [x.name for x in (await s.list_tools()).tools]
    assert "memory_recall" in asyncio.run(go())


def test_stdio_server_is_not_wrapped_differently():
    # the guard only replaces the HTTP app builders; tools are the same object set
    mcp = server_mod.make_server_from_env({"AMES_API_KEY": KEY, "AMES_URL": "http://ames.test"})
    names = [x.name for x in asyncio.run(mcp.list_tools())]
    assert "memory_recall" in names


def test_key_file_is_read_when_env_key_unset(tmp_path):
    f = tmp_path / "ames.key"
    f.write_text(KEY + "\n")
    assert server_mod.api_key_from_env({"AMES_API_KEY_FILE": str(f)}) == KEY
    assert server_mod.api_key_from_env({"AMES_API_KEY": "envkey", "AMES_API_KEY_FILE": str(f)}) == "envkey"
    assert server_mod.api_key_from_env({}) == ""


def test_unreadable_key_file_refuses_to_start(tmp_path):
    from mcp_server.client import AmesError
    missing = str(tmp_path / "nope.key")
    with pytest.raises(AmesError, match="AMES_API_KEY_FILE unreadable") as e:
        server_mod.make_server_from_env({"AMES_API_KEY_FILE": missing, "AMES_URL": "http://ames.test"})
