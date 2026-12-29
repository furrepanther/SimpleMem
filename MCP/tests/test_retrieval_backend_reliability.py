import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from config.settings import Settings
from server.auth.models import MemoryEntry
from server.mcp_handler import MCPHandler


def _make_handler(client, *, local_entry=None, timeouts=None):
    MCPHandler._invalidate_memory_caches()
    MCPHandler._retrieve_inflight.clear()
    MCPHandler._retrieve_inflight_ts.clear()
    handler = object.__new__(MCPHandler)
    handler.user = SimpleNamespace(user_id="global", table_name="mem_global")
    handler.settings = SimpleNamespace(
        memory_retrieve_backend_url="http://backend.invalid/search",
        memory_retrieve_backend_global_only=True,
        memory_retrieve_backend_timeout_ms=5000,
        memory_mutation_backend_timeout_ms=3000,
        memory_retrieve_max_query_chars=4096,
        memory_retrieve_max_top_k=10,
        memory_retrieve_result_cache_ttl_ms=2000,
        memory_retrieve_result_cache_entries=32,
        memory_retrieve_negative_cache_ttl_ms=3000,
        memory_retrieve_negative_cache_entries=32,
    )

    async def get_client(timeout_s):
        if timeouts is not None:
            timeouts.append(timeout_s)
        return client

    async def get_entry(table_name, entry_id):
        assert table_name == "mem_global"
        return local_entry if local_entry and local_entry.entry_id == entry_id else None

    async def retrieve(**kwargs):
        return [local_entry] if local_entry else []

    handler._get_fastpath_client = get_client
    handler._memory_backend_base_url = lambda: "http://backend.invalid"
    handler.vector_store = SimpleNamespace(get_entry=get_entry)
    handler._get_retriever = lambda: SimpleNamespace(retrieve=retrieve)
    return handler


def _payload(response):
    return json.loads(response["content"][0]["text"])


def _timeout_response(request):
    raise httpx.ReadTimeout("backend deadline expired", request=request)


def _pending_response(request):
    return httpx.Response(
        503,
        json={
            "detail": {
                "error": "semantic_refresh_pending",
                "retryable": True,
                "gated": True,
            }
        },
    )


@pytest.mark.parametrize(
    ("response_factory", "expected_error"),
    [
        (_timeout_response, "memory_backend_timeout"),
        (_pending_response, "semantic_refresh_pending"),
    ],
)
def test_backend_failure_returns_visible_local_partial_without_caching(
    response_factory, expected_error
):
    async def run():
        local = MemoryEntry(
            entry_id="local-1", lossless_restatement="local durable result"
        )

        def respond(request):
            return response_factory(request)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        ) as client:
            handler = _make_handler(client, local_entry=local)
            response = await handler._handle_tools_call(
                {
                    "name": "memory_retrieve",
                    "arguments": {"query": "a useful memory query", "top_k": 5},
                }
            )

        assert response["isError"] is True
        payload = _payload(response)
        assert payload["retrieval_status"] == "partial"
        assert payload["shared_memory_status"] == "unavailable"
        assert payload["shared_memory_error"] == expected_error
        assert payload["partial_source"] == "simplemem_local"
        assert [row["entry_id"] for row in payload["results"]] == ["local-1"]
        assert "backend deadline expired" not in json.dumps(response)
        assert not MCPHandler._retrieve_cache
        assert not MCPHandler._retrieve_negative_cache

    asyncio.run(run())


def test_exact_lookup_keeps_backend_failure_fail_closed():
    async def run():
        def respond(request):
            return _timeout_response(request)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        ) as client:
            handler = _make_handler(client)
            response = await handler._handle_tools_call(
                {
                    "name": "memory_retrieve",
                    "arguments": {
                        "query": "missing-exact-id",
                        "force_exact": True,
                    },
                }
            )

        assert response["isError"] is True
        payload = _payload(response)
        assert payload["retrieval_status"] == "degraded"
        assert payload["shared_memory_error"] == "memory_backend_timeout"
        assert payload["results"] == []
        assert not MCPHandler._retrieve_cache
        assert not MCPHandler._retrieve_negative_cache

    asyncio.run(run())


def test_backend_recovery_is_not_hidden_by_cached_partial_results():
    async def run():
        calls = []
        local = MemoryEntry(
            entry_id="local-1", lossless_restatement="local durable result"
        )

        def respond(request):
            calls.append(request)
            if len(calls) == 1:
                raise httpx.ReadTimeout(
                    "first backend request timed out", request=request
                )
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "results": [
                        {"entry_id": "shared-1", "content": "shared result"}
                    ],
                    "total_available": 1,
                },
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        ) as client:
            handler = _make_handler(client, local_entry=local)
            params = {
                "name": "memory_retrieve",
                "arguments": {"query": "repeat after backend recovery", "top_k": 5},
            }
            first = await handler._handle_tools_call(params)
            second = await handler._handle_tools_call(params)

        assert first["isError"] is True
        assert second.get("isError") is not True
        assert len(calls) == 2
        payload = _payload(second)
        assert "retrieval_status" not in payload
        assert [row["entry_id"] for row in payload["results"]] == [
            "local-1",
            "shared-1",
        ]

    asyncio.run(run())


def test_mutation_timeout_is_independent_of_retrieval_timeout():
    async def run():
        seen_timeouts = []
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"updated": True})
            )
        ) as client:
            handler = _make_handler(client, timeouts=seen_timeouts)
            await handler._memory_mutation_backend_call(
                action="update", entry_id="lg-record-1", payload={"content": "x"}
            )

        assert seen_timeouts == [3.0]

    asyncio.run(run())


@pytest.mark.parametrize(
    "actions", [("retrieve", "mutate"), ("mutate", "retrieve")]
)
def test_shared_http_client_applies_timeout_per_request_in_either_order(actions):
    async def run():
        requests = []

        def respond(request):
            requests.append(
                (request.url.path, request.extensions.get("timeout", {}))
            )
            if request.url.path.endswith("/search"):
                return httpx.Response(
                    200,
                    json={"status": "ok", "results": [], "total_available": 0},
                )
            return httpx.Response(200, json={"updated": True})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        ) as client:
            handler = _make_handler(client)
            handler.settings.memory_retrieve_backend_timeout_ms = 6400
            handler.settings.memory_mutation_backend_timeout_ms = 1800

            for action in actions:
                if action == "retrieve":
                    await handler._memory_retrieve_fastpath(
                        query="timeout isolation", top_k=1
                    )
                else:
                    await handler._memory_mutation_backend_call(
                        action="update",
                        entry_id="lg-timeout-isolation",
                        payload={"content": "unchanged test data"},
                    )

        observed = {
            path: timeout.get("read")
            for path, timeout in requests
        }
        assert observed["/search"] == 6.4
        assert observed["/memory/update"] == 1.8

    asyncio.run(run())


def test_settings_keep_retrieval_and_mutation_timeouts_separate(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTIGRAVITY_SIMPLEMEM_MEMORY_RETRIEVE_BACKEND_TIMEOUT_MS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_SIMPLEMEM_MEMORY_MUTATION_BACKEND_TIMEOUT_MS", raising=False)
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret-for-isolated-settings")
    monkeypatch.setenv("ENCRYPTION_KEY", "test-encryption-key-for-isolated-settings")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LANCEDB_PATH", str(tmp_path / "lancedb"))
    monkeypatch.setenv("USER_DB_PATH", str(tmp_path / "users.db"))
    monkeypatch.setenv("DURABLE_QUEUE_DB_PATH", str(tmp_path / "jobs.db"))
    defaults = Settings()
    assert defaults.memory_retrieve_backend_timeout_ms == 3000
    assert defaults.memory_mutation_backend_timeout_ms == 3000

    monkeypatch.setenv("ANTIGRAVITY_SIMPLEMEM_MEMORY_RETRIEVE_BACKEND_TIMEOUT_MS", "6400")
    monkeypatch.setenv("ANTIGRAVITY_SIMPLEMEM_MEMORY_MUTATION_BACKEND_TIMEOUT_MS", "1800")
    configured = Settings()
    assert configured.memory_retrieve_backend_timeout_ms == 6400
    assert configured.memory_mutation_backend_timeout_ms == 1800
