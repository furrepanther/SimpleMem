"""Exact Lance reads and update receipts must reflect durable storage state."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from server.database.vector_store import MultiTenantVectorStore
from server.mcp_handler import MCPHandler


class BrokenTable:
    def count_rows(self):
        return 1

    def search(self):
        return self

    def where(self, *_args):
        return self

    def limit(self, *_args):
        return self

    def to_pandas(self):
        raise OSError("synthetic Lance read failure")


def broken_store():
    store = object.__new__(MultiTenantVectorStore)
    store._get_table = lambda _table_name: BrokenTable()
    return store


def fixture_entry():
    return SimpleNamespace(
        entry_id="fixture-id",
        lossless_restatement="original",
        keywords=[],
        timestamp=None,
        location=None,
        persons=[],
        entities=[],
        topic=None,
    )


def test_exact_read_storage_failure_is_not_reported_as_missing():
    with pytest.raises(OSError, match="synthetic Lance read failure"):
        asyncio.run(broken_store().get_entry("mem_fixture", "fixture-id"))


def test_exact_retrieval_does_not_fall_back_after_local_storage_failure():
    handler = object.__new__(MCPHandler)
    handler.user = SimpleNamespace(user_id="global", table_name="mem_global")
    handler.vector_store = broken_store()
    handler._memory_retrieve_fastpath = AsyncMock()

    with pytest.raises(OSError, match="synthetic Lance read failure"):
        asyncio.run(handler._memory_retrieve_exact(query="fixture-id", top_k=1))

    handler._memory_retrieve_fastpath.assert_not_awaited()


def test_exact_retrieval_storage_failure_is_not_cached_as_a_miss():
    MCPHandler._invalidate_memory_caches()
    handler = object.__new__(MCPHandler)
    handler.settings = SimpleNamespace(
        memory_retrieve_max_query_chars=4096,
        memory_retrieve_max_top_k=10,
        memory_retrieve_result_cache_ttl_ms=2000,
        memory_retrieve_result_cache_entries=32,
        memory_retrieve_negative_cache_ttl_ms=3000,
        memory_retrieve_negative_cache_entries=32,
    )
    handler.user = SimpleNamespace(user_id="global", table_name="mem_global")
    handler.vector_store = broken_store()
    handler._enter_read_gate = AsyncMock()
    handler._exit_read_gate = AsyncMock()

    with pytest.raises(OSError, match="synthetic Lance read failure"):
        asyncio.run(
            handler._tool_memory_retrieve(
                {"query": "fixture-id", "force_exact": True}
            )
        )

    assert not MCPHandler._retrieve_cache
    assert not MCPHandler._retrieve_negative_cache
    assert not MCPHandler._retrieve_inflight
    MCPHandler._invalidate_memory_caches()


def test_jsonrpc_exact_read_failure_is_visible_and_recovers_without_cached_miss(
    deliver_ready_message,
):
    MCPHandler._invalidate_memory_caches()
    handler = object.__new__(MCPHandler)
    handler.initialized = True
    handler.settings = SimpleNamespace(
        memory_retrieve_max_query_chars=4096,
        memory_retrieve_max_top_k=10,
    )
    handler.user = SimpleNamespace(user_id="global", table_name="mem_global")
    handler.vector_store = broken_store()
    handler._memory_retrieve_fastpath = AsyncMock(return_value={"results": []})
    request = {
        "jsonrpc": "2.0",
        "id": 91,
        "method": "tools/call",
        "params": {
            "name": "memory_retrieve",
            "arguments": {"query": "fixture-id", "force_exact": True},
        },
    }

    async def exercise():
        failed = json.loads(
            await deliver_ready_message(handler, json.dumps(request))
        )
        assert failed["id"] == 91
        assert failed["error"]["code"] == -32603
        assert not MCPHandler._retrieve_cache
        assert not MCPHandler._retrieve_negative_cache
        assert not MCPHandler._retrieve_inflight
        handler._memory_retrieve_fastpath.assert_not_awaited()

        handler.vector_store = SimpleNamespace(
            get_entry=AsyncMock(return_value=None)
        )
        request["id"] = 92
        recovered = json.loads(
            await deliver_ready_message(handler, json.dumps(request))
        )
        assert recovered["id"] == 92 and "error" not in recovered
        result = json.loads(recovered["result"]["content"][0]["text"])
        assert result["total"] == 0
        handler._memory_retrieve_fastpath.assert_awaited_once()

    try:
        asyncio.run(exercise())
    finally:
        MCPHandler._invalidate_memory_caches()


def test_update_does_not_route_to_shared_backend_after_local_storage_failure():
    handler = object.__new__(MCPHandler)
    handler.settings = SimpleNamespace(memory_write_max_content_chars=1000)
    handler.user = SimpleNamespace(user_id="global", table_name="mem_global")
    handler.vector_store = broken_store()
    handler._uses_memory_backend_id = lambda _entry_id: False
    handler._memory_backend_base_url = lambda: "http://127.0.0.1:8001"
    handler._memory_mutation_backend_call = AsyncMock()

    with pytest.raises(OSError, match="synthetic Lance read failure"):
        asyncio.run(
            handler._tool_memory_update(
                {"entry_id": "fixture-id", "content": "new content"}
            )
        )

    handler._memory_mutation_backend_call.assert_not_awaited()


def test_delete_does_not_route_to_shared_backend_after_local_storage_failure():
    handler = object.__new__(MCPHandler)
    handler.user = SimpleNamespace(user_id="global", table_name="mem_global")
    handler.vector_store = broken_store()
    handler._uses_memory_backend_id = lambda _entry_id: False
    handler._memory_backend_base_url = lambda: "http://127.0.0.1:8001"
    handler._memory_mutation_backend_call = AsyncMock()

    with pytest.raises(OSError, match="synthetic Lance read failure"):
        asyncio.run(
            handler._tool_memory_delete(
                {"entry_id": "fixture-id", "expected_content_sha256": "a" * 64}
            )
        )

    handler._memory_mutation_backend_call.assert_not_awaited()


def test_noop_lance_update_returns_verification_mismatch(tmp_path):
    store = MultiTenantVectorStore(str(tmp_path / "lance"), embedding_dimension=2)

    async def exercise():
        await store.add_entries("mem_fixture", [fixture_entry()], [[1.0, 0.0]])
        store._update_records = lambda *_args: None
        result = await store.update_entry(
            "mem_fixture", "fixture-id", {"lossless_restatement": "changed"}
        )

        assert result["found"] is True
        assert result["updated"] is False
        assert result["error"] == "table_update_verification_mismatch"
        persisted = await store.get_entry("mem_fixture", "fixture-id")
        assert persisted.lossless_restatement == "original"

    asyncio.run(exercise())


@pytest.mark.parametrize("mode", ["content", "metadata", "vector"])
def test_concurrent_replacement_cannot_produce_false_update_success(tmp_path, mode):
    store = MultiTenantVectorStore(str(tmp_path / "lance"), embedding_dimension=2)

    async def exercise():
        await store.add_entries("mem_fixture", [fixture_entry()], [[1.0, 0.0]])
        table = store._get_table("mem_fixture")
        original = store._row_to_record(table.to_pandas().iloc[0], table_dim=2)
        update_records = store._update_records

        def replace_with_original(table_name, where, values):
            store._delete_records(table_name, where)
            update_records(table_name, where, values)
            store._append_records(table_name, [original])

        store._update_records = replace_with_original
        updates = (
            {"lossless_restatement": "changed"}
            if mode == "content"
            else {"keywords": ["changed"]}
            if mode == "metadata"
            else {}
        )
        embedding = [0.0, 1.0] if mode == "vector" else None
        result = await store.update_entry(
            "mem_fixture", "fixture-id", updates, embedding=embedding
        )

        assert result["found"] is True
        assert result["updated"] is False
        assert result["error"] == "table_update_verification_mismatch"
        persisted = await store.get_entry("mem_fixture", "fixture-id")
        assert persisted.lossless_restatement == "original"

    asyncio.run(exercise())


def test_update_readback_storage_failure_is_not_reported_as_success(tmp_path):
    store = MultiTenantVectorStore(str(tmp_path / "lance"), embedding_dimension=2)

    async def exercise():
        await store.add_entries("mem_fixture", [fixture_entry()], [[1.0, 0.0]])
        table = store._get_table("mem_fixture")

        class QueryProxy:
            def __init__(self, query, fail_readback):
                self.query = query
                self.fail_readback = fail_readback

            def where(self, clause):
                self.query = self.query.where(clause)
                return self

            def limit(self, value):
                self.query = self.query.limit(value)
                return self

            def to_pandas(self):
                if self.fail_readback:
                    raise OSError("synthetic Lance verification failure")
                return self.query.to_pandas()

        class TableProxy:
            def __init__(self, inner):
                self.inner = inner
                self.search_count = 0

            def count_rows(self):
                return self.inner.count_rows()

            def search(self):
                self.search_count += 1
                return QueryProxy(self.inner.search(), self.search_count == 2)

            def update(self, *, where, values):
                self.inner.update(where=where, values=values)

        proxy = TableProxy(table)
        store._get_table = lambda _table_name: proxy
        result = await store.update_entry(
            "mem_fixture", "fixture-id", {"lossless_restatement": "changed"}
        )

        assert result["found"] is True
        assert result["updated"] is False
        assert result["error"] == "table_update_verification_failed"

    asyncio.run(exercise())


def test_successful_content_metadata_and_vector_update_is_verified(tmp_path):
    store = MultiTenantVectorStore(str(tmp_path / "lance"), embedding_dimension=2)

    async def exercise():
        await store.add_entries("mem_fixture", [fixture_entry()], [[1.0, 0.0]])
        result = await store.update_entry(
            "mem_fixture",
            "fixture-id",
            {"lossless_restatement": "changed", "keywords": ["verified"]},
            embedding=[0.3, 0.7],
        )

        assert result["found"] is True
        assert result["updated"] is True
        persisted = await store.get_entry("mem_fixture", "fixture-id")
        assert persisted.lossless_restatement == "changed"
        assert persisted.keywords == ["verified"]

    asyncio.run(exercise())
