# AMES MCP server (v1)

Exposes agent-memory-es as an MCP memory tool (Claude Code, Agent Builder, Hermes, any MCP client).
Thin HTTP wrapper over the AMES REST API; adds no ranking/dedup logic and does not touch `backend/app/`.

## Tools
| tool | notes |
|---|---|
| `memory_recall(query, k=8, visibility?, kinds?, as_of?)` | read-only. k clamped 1-50. Results are confidence-descending (the first hit is the best one) and carry `confidence`; when a cross-encoder rerank ran (hits carry `rerank_rank`) the backend's rerank order is kept. |
| `memory_reflect(question)` | read-only; backend may call an LLM, slower. |
| `memory_stats()` | read-only; counts/models/pages visible to the key. |
| `memory_find_related(doc_id, kind="semantic", threshold=0.3, k=5)` | read-only. Hidden connections: similar-but-unlinked memories for one id; hypotheses, never auto-linked. |
| `memory_links_list(status?, edge_source?, size=50)` | read-only. Stored edges visible to this key (`status`: active/proposed/rejected, `edge_source`: human/near_dup/co_occurrence). |
| `memory_links_structure(kind="semantic")` | read-only. Orphan rate, components, largest component, degree hubs, articulation-point bridges of the key's bank. |
| `memory_retain(text, kind="semantic", visibility="private", occurred_at?)` | WRITE. Only registered when `ALLOW_WRITE=1`; otherwise it does not exist in `tools/list`. |
| `memory_links_link(src, dst, kind="semantic", reason?)` | WRITE (ALLOW_WRITE). Human edge between two visible memories. |
| `memory_links_approve(edge_id)` | WRITE (ALLOW_WRITE). Activate a pass-proposed edge (owner only). |
| `memory_links_reject(edge_id)` | WRITE (ALLOW_WRITE). Reject a proposed edge; the pair is never re-proposed. |

## Config (env)
- `AMES_API_KEY` (required): the server refuses to start without it. Only sent as `X-API-Key`; never logged or put in errors.
- `AMES_URL` (default `http://localhost:8123`), `AMES_TIMEOUT` (default 30s), `ALLOW_WRITE` (`1/true/yes/on`, default off).

## Visibility and scope
Scope is the key identity: the key decides the private bank (`owner_id`) and which team/common
memories are visible. `visibility` on `memory_recall` only *narrows* results to private/team/common.
The backend recall API has no visibility parameter, so the filter is applied in this server after
fetching the top 50 hits (backend max) when a filter is set; a narrow filter on a sparse bank can return fewer than k, and the response carries a best-effort `note` (with the hint to narrow the query or drop the filter) when matches may exist below the scanned window.
`memory_retain` passes `visibility` through (default `private`); team/common are shared with others,
so enable writes deliberately.

## Run
    cd backend && pip install -r mcp_server/requirements.txt
    AMES_API_KEY=... python -m mcp_server                                  # stdio
    AMES_API_KEY=... python -m mcp_server --transport streamable-http --port 8124   # http://127.0.0.1:8124/mcp

The HTTP transport requires the server's own key on every request (`x-api-key: <key>` or
`Authorization: Bearer <key>`); without it the answer is 401 and nothing reaches the MCP layer.
Keep it on loopback (default) anyway. Prefer stdio, one server per identity.

Claude Code:  `claude mcp add ames -e AMES_API_KEY=... -e AMES_URL=http://localhost:8123 -- python -m mcp_server` (cwd `backend/`)
Hermes (`config.yaml`): `mcp_servers: {ames: {command: python3, args: ["-m","mcp_server"], cwd: .../backend, env: {AMES_API_KEY: ..., ALLOW_WRITE: "0"}}}`

Docker: `docker build -f backend/mcp_server/Dockerfile -t ames-mcp backend/` then
`docker run -i --rm --network host -e AMES_API_KEY -e AMES_URL=http://localhost:8123 ames-mcp` (stdio).
The image defaults `AMES_URL` to `http://host.docker.internal:8123` (Docker Desktop bridge); under
`--network host` on Linux `host.docker.internal` does not resolve, so set `AMES_URL=http://localhost:8123`
explicitly as above (on the host network the backend is reachable at `localhost`).

## Tests
    cd backend && python -m pytest mcp_server/tests            # unit (mocked backend)
    AMES_SMOKE_KEY=<scratch-owner key> python -m pytest mcp_server/tests/test_live_smoke.py   # live, recall/stats only
    AMES_API_KEY=... python -m mcp_server.scripts.handshake_demo "query"   # prints a real client transcript

Design: official SDK `FastMCP` (`mcp>=1.2,<2`; 2.x renamed it) for stdio + streamable-http and schemas from type hints.
