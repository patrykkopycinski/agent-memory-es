"""Serve this server's own usage rules as an MCP skill (the `io.modelcontextprotocol/skills` extension).

Why a custom layer: the MCP Python SDK (1.x and 2.3.0 alike) has no `skills/*` support. Its
`ClientRequest` is a fixed union of request models, so an unknown method is refused with -32602
before any handler runs. This module widens the union by the two skills requests, advertises the
extension, and serves one skill whose body is built from the same rules the tools enforce.

Off unless `MCP_SKILLS=1`: with the flag unset `attach_skills` returns the server untouched.

How it fits together (all four pieces are needed):
  1. request/result models for `skills/list` and `skills/get`;
  2. a RootModel-widened request union: `BaseSession` validates with `<type>.model_validate`, which a
     bare `Union` does not have;
  3. a `ServerSession` subclass that sets `_receive_request_type` AFTER the stock `__init__` (safe: the
     receive loop starts in `__aenter__`, not in `__init__`);
  4. a low-level `Server` subclass that adds the extension capability and builds that session.
     `Server.run` constructs the session through the module-global name `ServerSession`, so `run` binds
     that name to the subclass for the duration of the call.

Both transports go through that one `run`: stdio calls it directly, and the streamable-http manager is
handed the same low-level server object as `app=` and calls its `run` (it never imports `ServerSession`
itself). So swapping the class of `FastMCP._mcp_server` is enough for stdio and HTTP alike.

The subclass also overrides `_handle_message`: the stock dispatcher matches
`RequestResponder(request=ClientRequest(...))`, and once the union is widened no request is a
`ClientRequest` any more, so the stock arms would drop every request unanswered.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Literal, Optional, Union

import mcp.types as t
from mcp.server.fastmcp import FastMCP
from mcp.server.lowlevel import Server
from mcp.server.session import ServerSession as _StockServerSession
from pydantic import RootModel

SKILLS_EXTENSION = "io.modelcontextprotocol/skills"
SERVER_NAME = "agent-memory-es"
SKILL_NAME = "ames-recall-and-retain"
FLAG = "MCP_SKILLS"
SKILL_URI = f"skill://{SERVER_NAME}/{SKILL_NAME}/SKILL.md"
TRUE = {"1", "true", "yes", "on"}


def skills_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(FLAG, "")).strip().lower() in TRUE


# --- the skill body: derived from the README so the two cannot drift apart ---------------------
#
# The README is the statement of record for these rules (its tools table and "Visibility and scope"
# section). The skill repeats the parts a caller must act on, and nothing the tools do not enforce.

_RECALL_RULES = (
    "`memory_recall(query, k=8, visibility?, kinds?, as_of?)` is read-only.",
    "`k` is clamped to 1-50. Results are ordered best first and carry `confidence`.",
    "When a cross-encoder rerank ran (hits carry `rerank_rank`), the backend's rerank order wins over `confidence`.",
    "Scope comes from the API key, never from a parameter: the key decides the private bank and which "
    "team/common memories are visible.",
    "`visibility` only narrows, to private / team / common. The backend has no visibility parameter, so "
    "the filter runs in this server over the top 50 hits.",
    "A narrow visibility filter on a sparse bank can return fewer than `k` matches, with a best-effort `note`. "
    "When that happens, narrow the query or drop the filter.",
)

_RETAIN_RULES = (
    "`memory_retain(text, kind=\"semantic\", visibility=\"private\", occurred_at?)` is a WRITE.",
    "It exists only when the server was started with `ALLOW_WRITE=1`; otherwise it is not in `tools/list`.",
    "`kind` is episodic (an event), semantic (a fact) or procedural (a how-to).",
    "`visibility` defaults to `private`. `team` and `common` are shared with other keys' owners, so share "
    "deliberately.",
    "Retain what is worth keeping across sessions: decisions with their reasons, verified environment facts, "
    "corrections and root causes. Never secrets or API keys.",
)

_SKILL_BODY = "\n".join(
    [
        f"# {SKILL_NAME}",
        "",
        "How to recall from and retain to this memory bank through its MCP tools.",
        "",
        "## Recall",
        *[f"- {line}" for line in _RECALL_RULES],
        "",
        "## Retain",
        *[f"- {line}" for line in _RETAIN_RULES],
        "",
    ]
)


def skill_text() -> str:
    """The skill document: YAML frontmatter (name, description) then the body."""
    frontmatter = (
        "---\n"
        f"name: {SKILL_NAME}\n"
        "description: How to recall from and retain to agent-memory-es through its MCP tools - the "
        "ordering of recall results, the key-scoped visibility filter, and when memory_retain exists "
        "and what to store.\n"
        "---\n"
    )
    return frontmatter + _SKILL_BODY


def _digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def skill_entry() -> dict:
    """One entry in the `skills/list` shape, including the digest of the exact bytes served."""
    text = skill_text()
    fm = re.search(r"^name: (.+)$", text, re.M).group(1)
    desc = re.search(r"^description: (.+)$", text, re.M).group(1)
    return {
        "uri": SKILL_URI,
        "frontmatter": {"name": fm, "description": desc},
        "resources": [{"uri": SKILL_URI, "digest": _digest(text), "size": len(text.encode("utf-8"))}],
    }


# --- wire models -------------------------------------------------------------------------------
# Field names follow the extension's wire shape as observed from a client that implements it:
# `skills/list` -> {"skills": [ENTRY], "ttlMs", "cacheScope"}; `skills/get` -> {"skill": ENTRY, ...}.


class SkillEntry(t.Result):
    uri: str
    frontmatter: dict
    resources: list[dict]


class SkillListRequest(t.PaginatedRequest[Literal["skills/list"]]):
    method: Literal["skills/list"] = "skills/list"


class SkillGetRequestParams(t.RequestParams):
    uri: str


class SkillGetRequest(t.Request[SkillGetRequestParams, Literal["skills/get"]]):
    method: Literal["skills/get"] = "skills/get"
    params: SkillGetRequestParams


class SkillListResult(t.Result):
    skills: list[SkillEntry]
    ttlMs: int = 0
    cacheScope: str = "private"


class SkillGetResult(t.Result):
    skill: SkillEntry
    ttlMs: int = 0
    cacheScope: str = "private"


# `ClientRequest` is a RootModel whose root annotation is a plain `types.UnionType`.
_STOCK_REQUESTS = t.ClientRequest.__pydantic_fields__["root"].annotation


class SkillsClientRequest(RootModel[Union[_STOCK_REQUESTS, SkillListRequest, SkillGetRequest]]):
    """The stock client-request union plus the two skills requests."""


# --- session and server ------------------------------------------------------------------------


class SkillsServerSession(_StockServerSession):
    """The stock session, validating incoming requests against the widened union."""

    def __init__(self, read_stream, write_stream, init_options, stateless: bool = False) -> None:
        super().__init__(read_stream, write_stream, init_options, stateless=stateless)
        self._receive_request_type = SkillsClientRequest


class SkillsServer(Server):
    """The low-level server with the skills extension.

    `run` rebinds a module-global name while it is live. Each HTTP session opens its own `run`, nested on
    the same thread, and the innermost `finally` restores what the outer one set, so concurrent HTTP
    sessions are safe; two servers in separate threads serving at once are not.
    """

    async def _skills_list(self, _req: SkillListRequest) -> SkillListResult:
        return SkillListResult(skills=[SkillEntry(**skill_entry())])

    async def _skills_get(self, req: SkillGetRequest) -> SkillGetResult:
        if req.params.uri != SKILL_URI:
            raise KeyError(f"unknown skill: {req.params.uri}")
        return SkillGetResult(skill=SkillEntry(**skill_entry()))

    def create_initialization_options(self, **kw):
        options = super().create_initialization_options(**kw)
        options.capabilities.extensions = {SKILLS_EXTENSION: {}}
        return options

    async def _handle_message(self, message, session, lifespan_context, raise_exceptions: bool = False):
        # Route every request through the stock `_handle_request` (it owns the `request_handlers`
        # dispatch, error handling and cancellation). Only a `ClientNotification` or an `Exception`
        # goes to the stock `_handle_message`, whose request arm cannot match the widened type.
        if isinstance(getattr(message, "request", None), SkillsClientRequest):
            with message:
                await self._handle_request(message, message.request.root, session, lifespan_context, raise_exceptions)
            return
        await super()._handle_message(message, session, lifespan_context, raise_exceptions)

    async def run(self, read_stream, write_stream, initialization_options, raise_exceptions: bool = False,
                  stateless: bool = False):
        import mcp.server.lowlevel.server as lowlevel

        stock = lowlevel.ServerSession
        lowlevel.ServerSession = SkillsServerSession
        try:
            return await super().run(read_stream, write_stream, initialization_options,
                                      raise_exceptions=raise_exceptions, stateless=stateless)
        finally:
            lowlevel.ServerSession = stock


def attach_skills(mcp: FastMCP, env=None) -> FastMCP:
    """Turn `mcp`'s low-level server into a skills-serving one. No-op unless the flag is set."""
    if not skills_enabled(env):
        return mcp
    low = mcp._mcp_server
    low.__class__ = SkillsServer
    low.request_handlers[SkillListRequest] = low._skills_list
    low.request_handlers[SkillGetRequest] = low._skills_get
    mcp.resource(SKILL_URI, mime_type="text/markdown")(skill_text)
    return mcp
