"""Inbound key check for the streamable-http transport.

The server attaches its one AMES key to every backend call, so without a check here anyone who can
open a TCP connection to the port acts as the key owner. Loopback is not an auth boundary. Same model
as the harness bridge: the caller presents the SAME key, as `x-api-key: <key>` or
`Authorization: Bearer <key>`; anything else gets 401 before the MCP layer sees the request.
"""
import hmac
import json

from mcp.server.fastmcp import FastMCP


def key_ok(headers: dict, key: str) -> bool:
    if not key:
        return False
    want = key.encode()

    def same(v) -> bool:
        return hmac.compare_digest(str(v or "").strip().encode(), want)

    if same(headers.get("x-api-key")):
        return True
    authz = str(headers.get("authorization") or "")
    return authz.lower().startswith("bearer ") and same(authz[7:])


def require_key(app, key: str):
    """ASGI wrapper: HTTP requests without the key get 401; lifespan and other scopes pass through."""
    body = json.dumps({"error": "unauthorized: send the AMES key as x-api-key or "
                                "Authorization: Bearer"}).encode()

    async def guarded(scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                       for k, v in scope.get("headers", [])}
            if not key_ok(headers, key):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"www-authenticate", b"Bearer")]})
                await send({"type": "http.response.body", "body": body})
                return
        await app(scope, receive, send)

    return guarded


def guard_http(mcp: FastMCP, key: str) -> FastMCP:
    """Every way FastMCP builds its HTTP app goes through these two methods; wrap both."""
    for name in ("streamable_http_app", "sse_app"):
        build = getattr(mcp, name)
        setattr(mcp, name, lambda *a, _build=build, **kw: require_key(_build(*a, **kw), key))
    return mcp
