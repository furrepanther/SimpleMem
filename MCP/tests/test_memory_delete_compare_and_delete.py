import asyncio
import hashlib
from types import SimpleNamespace

from server.auth.models import MemoryEntry, User
from server.database.vector_store import MultiTenantVectorStore
from server.mcp_handler import MCPHandler


def _entry(entry_id: str, content: str) -> MemoryEntry:
    return MemoryEntry(
        entry_id=entry_id,
        lossless_restatement=content,
        keywords=["review"],
        topic="temporary-review",
    )


def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _handler(store: MultiTenantVectorStore) -> MCPHandler:
    store.set_pending_replay_checker(lambda _table_name, _entry_id: False)
    handler = object.__new__(MCPHandler)
    handler.user = User(user_id="delete-test-user")
    handler.user.table_name = "mem_delete"
    handler.vector_store = store
    handler.settings = type("Settings", (), {"memory_retrieve_backend_url": ""})()
    return handler


def test_memory_delete_returns_atomic_proof_and_exact_absence(tmp_path) -> None:
    store = MultiTenantVectorStore(str(tmp_path / "lancedb"), embedding_dimension=2)
    content = "temporary evidence to remove"

    async def exercise() -> dict:
        assert await store.add_entries(
            "mem_delete", [_entry("delete-me", content)], [[1.0, 0.0]]
        ) == 1
        return await _handler(store)._tool_memory_delete(
            {
                "entry_id": "delete-me",
                "expected_content_sha256": _sha256(content),
            }
        )

    result = asyncio.run(exercise())

    assert result == {
        "found": True,
        "deleted": True,
        "verified": True,
        "atomic": True,
        "entry_id": "delete-me",
        "content_sha256": _sha256(content),
        "absence_verified": True,
    }
    assert asyncio.run(store.get_entry("mem_delete", "delete-me")) is None


def test_memory_delete_mismatch_is_an_explicit_conflict_and_preserves_record(
    tmp_path,
) -> None:
    store = MultiTenantVectorStore(str(tmp_path / "lancedb"), embedding_dimension=2)
    content = "keep this evidence"

    async def exercise() -> tuple[dict, MemoryEntry | None]:
        assert await store.add_entries(
            "mem_delete", [_entry("keep-me", content)], [[1.0, 0.0]]
        ) == 1
        result = await store.delete_entry(
            "mem_delete",
            "keep-me",
            expected_content_sha256=_sha256("different bytes"),
        )
        return result, await store.get_entry("mem_delete", "keep-me")

    result, current = asyncio.run(exercise())

    assert result["deleted"] is False
    assert result["conflict"] is True
    assert result["error"] == "content_sha256_mismatch"
    assert result["entry_id"] == "keep-me"
    assert current is not None
    assert current.lossless_restatement == content


def test_memory_delete_requires_digest_and_never_blindly_deletes(tmp_path) -> None:
    store = MultiTenantVectorStore(str(tmp_path / "lancedb"), embedding_dimension=2)
    content = "digest is mandatory"

    async def exercise() -> tuple[dict, MemoryEntry | None]:
        assert await store.add_entries(
            "mem_delete", [_entry("digest-required", content)], [[1.0, 0.0]]
        ) == 1
        result = await _handler(store)._tool_memory_delete(
            {"entry_id": "digest-required"}
        )
        return result, await store.get_entry("mem_delete", "digest-required")

    result, current = asyncio.run(exercise())

    assert result["deleted"] is False
    assert result["error"] == "expected_content_sha256_required"
    assert current is not None
    assert current.lossless_restatement == content


def test_memory_delete_replacement_race_cannot_delete_replacement(tmp_path) -> None:
    store = MultiTenantVectorStore(str(tmp_path / "lancedb"), embedding_dimension=2)
    store.set_pending_replay_checker(lambda _table_name, _entry_id: False)
    original = "original evidence"
    replacement = "replacement evidence"

    async def exercise() -> tuple[dict, dict, MemoryEntry | None]:
        assert await store.add_entries(
            "mem_delete", [_entry("race", original)], [[1.0, 0.0]]
        ) == 1
        update_task = asyncio.create_task(
            store.update_entry(
                "mem_delete", "race", {"lossless_restatement": replacement}
            )
        )
        delete_task = asyncio.create_task(
            store.delete_entry(
                "mem_delete",
                "race",
                expected_content_sha256=_sha256(original),
            )
        )
        update_result, delete_result = await asyncio.gather(update_task, delete_task)
        return update_result, delete_result, await store.get_entry("mem_delete", "race")

    update_result, delete_result, current = asyncio.run(exercise())

    if delete_result.get("deleted"):
        assert update_result.get("updated") is False
        assert current is None
    else:
        assert delete_result.get("conflict") is True
        assert current is not None
        assert current.lossless_restatement == replacement


def test_memory_delete_remote_path_requires_the_same_verified_proof() -> None:
    handler = object.__new__(MCPHandler)
    handler.user = User(user_id="remote-delete-user")
    handler.settings = SimpleNamespace(memory_retrieve_backend_url="http://backend/search")
    expected = _sha256("remote evidence")
    captured: dict = {}

    async def backend_call(*, action: str, entry_id: str, payload: dict) -> dict:
        captured.update(action=action, entry_id=entry_id, payload=payload)
        return {
            "found": True,
            "deleted": True,
            "verified": True,
            "atomic": True,
            "absence_verified": True,
            "entry_id": entry_id,
            "content_sha256": expected,
        }

    handler._memory_mutation_backend_call = backend_call
    result = asyncio.run(
        handler._tool_memory_delete(
            {"entry_id": "sm-remote", "expected_content_sha256": expected}
        )
    )

    assert result["deleted"] is True
    assert captured == {
        "action": "delete",
        "entry_id": "sm-remote",
        "payload": {
            "reason": "mcp_memory_delete",
            "expected_content_sha256": expected,
        },
    }


def test_memory_delete_remote_queued_result_is_not_a_completion_proof() -> None:
    handler = object.__new__(MCPHandler)
    handler.user = User(user_id="remote-delete-user")
    handler.settings = SimpleNamespace(memory_retrieve_backend_url="http://backend/search")
    expected = _sha256("remote evidence")

    async def backend_call(*, action: str, entry_id: str, payload: dict) -> dict:
        return {"queued": True, "entry_id": entry_id}

    handler._memory_mutation_backend_call = backend_call
    result = asyncio.run(
        handler._tool_memory_delete(
            {"entry_id": "sm-remote", "expected_content_sha256": expected}
        )
    )

    assert result == {
        "deleted": False,
        "found": True,
        "entry_id": "sm-remote",
        "verified": False,
        "error": "memory_backend_delete_unverified",
    }
