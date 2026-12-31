"""
MCP Protocol Handler - JSON-RPC 2.0 over SSE.

Implements the Model Context Protocol for remote clients.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from .auth.models import User, MemoryEntry
from .core.answer_generator import AnswerGenerator
from .core.memory_builder import MemoryBuilder
from .core.retriever import Retriever
from .database.durable_job_store import CheckpointIntegrityError, DurableJobStore
from .database.vector_store import MultiTenantVectorStore

# Type alias for client manager (OpenRouter-compatible client manager)
ClientManager = object  # Duck-typed: OpenRouter-compatible client manager


@dataclass
class JsonRpcRequest:
    jsonrpc: str
    method: str
    id: Optional[int | str]
    params: Optional[dict] = None


@dataclass
class JsonRpcResponse:
    jsonrpc: str = "2.0"
    id: Optional[int | str] = None
    result: Optional[Any] = None
    error: Optional[dict] = None

    def to_dict(self):
        d = {"jsonrpc": self.jsonrpc, "id": self.id}
        if self.error:
            d["error"] = self.error
        else:
            d["result"] = self.result
        return d


MCP_VERSION = "2025-03-26"
SERVER_NAME = "simplemem"
SERVER_VERSION = "1.0.0"


class MemoryBackendUnavailable(RuntimeError):
    """Configured shared retrieval is incomplete; callers must retry."""

    def __init__(self, reason: str, *, details: dict[str, Any] | None = None):
        super().__init__(reason)
        self.details = dict(details or {})


class DurableRuntimeUnavailable(RuntimeError):
    """The durable service is draining or has not started; callers must retry."""


class MCPHandler:
    """Handles MCP protocol messages for a specific user session."""

    _runtime_lock: Optional[asyncio.Lock] = None
    _read_gate_lock: Optional[asyncio.Lock] = None
    _active_read_ops: int = 0
    _read_rejects: int = 0

    _durable_store: Optional[DurableJobStore] = None
    _service_lock_guard: Optional[Any] = None
    _durable_initialization_lock = threading.Lock()
    _durable_runtime_ready = False
    _runtime_event_loop: Optional[asyncio.AbstractEventLoop] = None
    _runtime_drained: Optional[asyncio.Event] = None
    _active_runtime_requests = 0
    _shared_settings: Optional[Any] = None
    _shared_vector_store: Optional[MultiTenantVectorStore] = None
    _shared_client_manager: Optional[ClientManager] = None
    _shared_fastpath_client: Optional[Any] = None
    _shared_user_store: Optional[Any] = None
    _shared_token_manager: Optional[Any] = None
    _worker_shutdown: Optional[asyncio.Event] = None
    _worker_tasks: list[asyncio.Task] = []
    _retention_task: Optional[asyncio.Task] = None
    _lease_recoveries: int = 0
    _retrieve_cache: dict[str, tuple[float, dict[str, Any]]] = {}
    _retrieve_cache_order: deque[str] = deque()
    _MAX_INFLIGHT = 1000
    _INFLIGHT_TTL_S = 300.0
    _retrieve_inflight: dict[str, asyncio.Future] = {}
    _retrieve_inflight_ts: dict[str, float] = {}
    _retrieve_negative_cache: dict[str, tuple[float, dict[str, Any]]] = {}
    _retrieve_negative_cache_order: deque[str] = deque()
    _query_cache: dict[str, tuple[float, dict[str, Any]]] = {}
    _query_cache_order: deque[str] = deque()
    _query_inflight: dict[str, asyncio.Future] = {}
    _query_inflight_ts: dict[str, float] = {}
    _memory_cache_generation: int = 0

    _write_stats: dict[str, int] = {
        "accepted": 0,
        "completed": 0,
        "failed": 0,
        "retryable_failures": 0,
        "rejected_admission": 0,
    }
    _write_status_by_job_id: dict[str, dict[str, Any]] = {}
    _write_status_order: deque[str] = deque()
    _write_stats_by_user: dict[str, dict[str, int]] = {}
    _MAX_USER_STATS = 10000

    @classmethod
    def _user_stats(cls, user_id: str) -> dict[str, int]:
        normalized_user_id = str(user_id)
        stats = cls._write_stats_by_user.get(normalized_user_id)
        if stats is not None:
            return stats
        if len(cls._write_stats_by_user) >= cls._MAX_USER_STATS:
            oldest_user_id = next(iter(cls._write_stats_by_user), None)
            if oldest_user_id is not None:
                cls._write_stats_by_user.pop(oldest_user_id, None)
        stats = {name: 0 for name in cls._write_stats}
        cls._write_stats_by_user[normalized_user_id] = stats
        return stats

    @classmethod
    def _user_write_stat(cls, user_id: str, key: str, amount: int = 1) -> int:
        stats = cls._user_stats(user_id)
        stats[key] = stats.get(key, 0) + amount
        return stats[key]

    @classmethod
    def _user_read_reject(cls, user_id: str) -> int:
        stats = cls._user_stats(user_id)
        stats["read_rejects"] = stats.get("read_rejects", 0) + 1
        return stats["read_rejects"]

    @classmethod
    def _add_inflight(
        cls,
        inflight_dict: dict[str, asyncio.Future],
        ts_dict: dict[str, float],
        key: str,
        future: asyncio.Future,
        *,
        preserve_pending: bool = False,
    ) -> None:
        now = time.monotonic()
        expired = [
            k for k, t in ts_dict.items()
            if now - t > cls._INFLIGHT_TTL_S
            and (not preserve_pending or k not in inflight_dict or inflight_dict[k].done())
        ]
        for k in expired:
            inflight_dict.pop(k, None)
            ts_dict.pop(k, None)
        if len(inflight_dict) >= cls._MAX_INFLIGHT:
            oldest_key = next(
                (k for k, value in inflight_dict.items() if not preserve_pending or value.done()),
                None,
            )
            if oldest_key is None:
                raise RuntimeError("memory_query_overloaded: in-flight limit reached")
            inflight_dict.pop(oldest_key, None)
            ts_dict.pop(oldest_key, None)
        inflight_dict[key] = future
        ts_dict[key] = now

    @classmethod
    def _remove_inflight(
        cls,
        inflight_dict: dict[str, asyncio.Future],
        ts_dict: dict[str, float],
        key: str,
        owner_future: asyncio.Future,
    ) -> None:
        current = inflight_dict.get(key)
        if current is owner_future:
            inflight_dict.pop(key, None)
            ts_dict.pop(key, None)

    def __init__(
        self,
        user: User,
        api_key: str,
        vector_store: MultiTenantVectorStore,
        client_manager: ClientManager,
        settings: Any,
    ):
        self.user = user
        self.api_key = api_key
        self.vector_store = vector_store
        self.client_manager = client_manager
        self.settings = settings
        self.initialized = False

        self._retriever: Optional[Retriever] = None
        self._answer_generator: Optional[AnswerGenerator] = None

        # The HTTP lifespan owns startup and shutdown. Never expose a handler
        # while startup is incomplete or releasing its service lock.
        with MCPHandler._durable_initialization_lock:
            if not MCPHandler._durable_runtime_ready or MCPHandler._service_lock_guard is None:
                raise RuntimeError("simplemem_durable_runtime_not_ready")
            if isinstance(vector_store, MultiTenantVectorStore):
                vector_store.set_pending_replay_checker(MCPHandler._durable_store.has_pending_entry)

    @classmethod
    def _initialize_durable_runtime(cls, settings: Any) -> bool:
        """Own the service lock before migration, recovery, or serving requests."""
        with cls._durable_initialization_lock:
            if cls._service_lock_guard is not None:
                if not cls._durable_runtime_ready:
                    raise RuntimeError("simplemem_durable_runtime_not_ready")
                return False
            created_store = cls._durable_store is None
            store = cls._durable_store or DurableJobStore(settings.durable_queue_db_path)
            guard = store.execution_locks.try_service()
            entered = False
            try:
                acquired = guard.__enter__()
                entered = True
                if not acquired:
                    raise RuntimeError("simplemem_service_already_running_for_queue")
                store._backfill_replayable_entries()
                recovered = store.recover_expired_leases(
                    max_retries=max(1, int(settings.memory_write_max_retries))
                )
            except BaseException:
                if entered:
                    guard.__exit__(None, None, None)
                if created_store:
                    store.close()
                raise
            cls._durable_store = store
            cls._service_lock_guard = guard
            cls._lease_recoveries += recovered
            return True

    @classmethod
    async def start_background_workers(
        cls,
        *,
        settings: Any,
        vector_store: MultiTenantVectorStore,
        client_manager: ClientManager,
        user_store: Any = None,
        token_manager: Any = None,
    ) -> None:
        if cls._runtime_lock is None:
            cls._runtime_lock = asyncio.Lock()
        async with cls._runtime_lock:
            cls._shared_settings = settings
            cls._shared_vector_store = vector_store
            cls._shared_client_manager = client_manager
            if user_store is not None:
                cls._shared_user_store = user_store
            if token_manager is not None:
                cls._shared_token_manager = token_manager
            acquired_here = cls._initialize_durable_runtime(settings)
            new_workers: list[asyncio.Task] = []
            new_retention: Optional[asyncio.Task] = None

            def create_task(coroutine: Any, *, name: str) -> asyncio.Task:
                try:
                    return asyncio.create_task(coroutine, name=name)
                except BaseException:
                    coroutine.close()
                    raise

            try:
                with cls._durable_initialization_lock:
                    loop = asyncio.get_running_loop()
                    if cls._runtime_event_loop is None:
                        cls._runtime_event_loop = loop
                        cls._runtime_drained = asyncio.Event()
                        cls._runtime_drained.set()
                    elif cls._runtime_event_loop is not loop:
                        raise RuntimeError("simplemem_runtime_event_loop_mismatch")
                if isinstance(vector_store, MultiTenantVectorStore):
                    vector_store.set_pending_replay_checker(cls._durable_store.has_pending_entry)
                if cls._worker_shutdown is None:
                    cls._worker_shutdown = asyncio.Event()
                cls._worker_shutdown.clear()
                if cls._retention_task is None:
                    new_retention = create_task(
                        cls._durable_retention_loop(),
                        name="simplemem-durable-retention",
                    )
                    cls._retention_task = new_retention
                target = max(1, int(settings.memory_write_workers))
                while len(cls._worker_tasks) < target:
                    idx = len(cls._worker_tasks) + 1
                    task = create_task(
                        cls._durable_worker_loop(idx),
                        name=f"simplemem-durable-worker-{idx}",
                    )
                    new_workers.append(task)
                    cls._worker_tasks.append(task)
                with cls._durable_initialization_lock:
                    cls._durable_runtime_ready = True
            except BaseException:
                # These tasks were created without yielding, so none has begun
                # processing an accepted job. Leave preexisting workers intact.
                created = new_workers + ([new_retention] if new_retention else [])
                for task in created:
                    task.cancel()
                cancelled_during_cleanup = False
                if created:
                    cleanup = asyncio.gather(*created, return_exceptions=True)
                    while True:
                        try:
                            await asyncio.shield(cleanup)
                            break
                        except asyncio.CancelledError:
                            if cleanup.cancelled():
                                raise RuntimeError("startup_cleanup_completion_unobservable")
                            cancelled_during_cleanup = True
                cls._worker_tasks = [task for task in cls._worker_tasks if task not in new_workers]
                if new_retention is not None:
                    cls._retention_task = None
                if acquired_here:
                    with cls._durable_initialization_lock:
                        cls._service_lock_guard.__exit__(None, None, None)
                        cls._service_lock_guard = None
                        cls._runtime_event_loop = None
                        cls._runtime_drained = None
                if cancelled_during_cleanup:
                    raise asyncio.CancelledError
                raise

    @classmethod
    async def stop_background_workers(cls) -> None:
        if cls._runtime_lock is None:
            cls._runtime_lock = asyncio.Lock()
        async with cls._runtime_lock:
            with cls._durable_initialization_lock:
                if cls._runtime_event_loop is not None and cls._runtime_event_loop is not asyncio.get_running_loop():
                    raise RuntimeError("simplemem_runtime_event_loop_mismatch")
                cls._durable_runtime_ready = False
                drained = cls._runtime_drained
            # An admitted request may still be performing a Lance mutation or
            # waiting for a durable job. Keep workers and ownership alive.
            if drained is not None:
                await drained.wait()
            if cls._worker_shutdown is not None:
                cls._worker_shutdown.set()
            if cls._retention_task is not None:
                cls._retention_task.cancel()
                await asyncio.gather(cls._retention_task, return_exceptions=True)
                cls._retention_task = None
            # Accepted jobs and their mutation threads must finish before their
            # batch locks or shared clients are released.
            if cls._worker_tasks:
                await asyncio.gather(*cls._worker_tasks)
            cls._worker_tasks = []
            if cls._shared_fastpath_client is not None:
                await cls._shared_fastpath_client.aclose()
                cls._shared_fastpath_client = None
            with cls._durable_initialization_lock:
                if cls._service_lock_guard is not None:
                    cls._service_lock_guard.__exit__(None, None, None)
                    cls._service_lock_guard = None
                cls._runtime_event_loop = None
                cls._runtime_drained = None

    @classmethod
    async def _sweep_expired_temporary_review_evidence(cls) -> dict[str, Any]:
        """Sweep a bounded number of explicitly expired temporary review records."""
        settings = cls._shared_settings
        vector_store = cls._shared_vector_store
        user_store = cls._shared_user_store
        if settings is None or vector_store is None or user_store is None:
            return {"status": "skipped", "reason": "retention_dependencies_unavailable"}

        max_records = max(
            1,
            int(
                getattr(settings, "memory_temporary_evidence_purge_batch_size", 32)
            ),
        )
        max_tables = max(
            1,
            int(
                getattr(settings, "memory_temporary_evidence_purge_max_tables", 128)
            ),
        )
        try:
            users = user_store.list_users(limit=max_tables)
        except Exception as exc:
            return {
                "status": "failed",
                "reason": f"user_table_enumeration_failed:{type(exc).__name__}",
            }

        remaining = max_records
        receipts: list[dict[str, Any]] = []
        for user in users:
            table_name = str(getattr(user, "table_name", "") or "").strip()
            if not table_name or remaining <= 0:
                break
            try:
                receipt = await vector_store.purge_expired_temporary_review_entries(
                    table_name,
                    limit=remaining,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                receipts.append(
                    {
                        "table_name": table_name,
                        "error": f"sweep_failed:{type(exc).__name__}",
                    }
                )
                continue
            selected = max(0, int(receipt.get("selected", 0) or 0))
            remaining = max(0, remaining - selected)
            if selected or receipt.get("deleted") or receipt.get("skipped"):
                receipts.append(receipt)

        deleted_count = sum(
            len(item.get("deleted", []))
            for item in receipts
            if isinstance(item.get("deleted"), list)
        )
        return {
            "status": "complete",
            "scope": "expired_temporary_review_evidence_only",
            "deleted_count": deleted_count,
            "receipts": receipts,
        }

    @classmethod
    async def _durable_retention_loop(cls) -> None:
        """Bound queue growth and sweep only expired, non-canonical review evidence."""
        await asyncio.sleep(60)
        while True:
            settings = cls._shared_settings
            store = cls._durable_store
            if settings is not None and store is not None:
                try:
                    store.purge_completed_jobs(
                        max_age_hours=int(
                            getattr(settings, "memory_write_retention_hours", 24)
                        )
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "durable_retention_error: %s", exc, exc_info=True
                    )
                try:
                    evidence_receipt = await cls._sweep_expired_temporary_review_evidence()
                    if evidence_receipt.get("deleted_count", 0):
                        cls._invalidate_memory_caches()
                        logging.getLogger(__name__).info(
                            "temporary_review_evidence_retention_receipt=%s",
                            json.dumps(evidence_receipt, ensure_ascii=False, sort_keys=True),
                        )
                    elif evidence_receipt.get("status") in {"failed", "skipped"}:
                        logging.getLogger(__name__).warning(
                            "temporary_review_evidence_retention_%s=%s",
                            evidence_receipt.get("status"),
                            evidence_receipt.get("reason", "unknown"),
                        )
                    else:
                        skipped_count = sum(
                            len(item.get("skipped", []))
                            for item in evidence_receipt.get("receipts", [])
                            if isinstance(item, dict)
                            and isinstance(item.get("skipped"), list)
                        )
                        if skipped_count:
                            logging.getLogger(__name__).warning(
                                "temporary_review_evidence_retention_proof_mismatch_count=%s",
                                skipped_count,
                            )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "temporary_review_evidence_retention_error: %s",
                        exc,
                        exc_info=True,
                    )
            await asyncio.sleep(
                max(60, int(getattr(settings, "memory_write_purge_interval_s", 3600)))
                if settings is not None
                else 3600
            )

    @classmethod
    async def _durable_worker_loop(cls, worker_idx: int) -> None:
        worker_id = f"w{worker_idx}-{uuid.uuid4().hex[:8]}"
        last_lease_recovery = 0.0
        while True:
            if cls._worker_shutdown is not None and cls._worker_shutdown.is_set():
                return
            settings = cls._shared_settings
            store = cls._durable_store
            if settings is None or store is None:
                await asyncio.sleep(0.2)
                continue

            try:
                lease_seconds = max(10, int(settings.memory_write_lease_seconds))
                now_monotonic = asyncio.get_running_loop().time()
                if worker_idx == 1 and (
                    now_monotonic - last_lease_recovery
                    >= max(1.0, lease_seconds / 2.0)
                ):
                    cls._lease_recoveries += store.recover_expired_leases(
                        max_retries=max(1, int(settings.memory_write_max_retries))
                    )
                    last_lease_recovery = now_monotonic
                # Hold every job lock from before claim through completion and
                # any cancellation cleanup; recovery skips live holders.
                with store.claim_locked_batch(
                    worker_id=worker_id,
                    batch_size=max(1, int(settings.memory_write_batch_max)),
                    lease_seconds=lease_seconds,
                ) as jobs:
                    if not jobs:
                        await asyncio.sleep(
                            max(
                                0.005, int(settings.memory_write_batch_max_wait_ms) / 1000.0
                            )
                        )
                        continue

                    for job in jobs:
                        job_id = str(job["job_id"])
                        cls._write_status_by_job_id[job_id] = {
                            "job_id": job_id,
                            "kind": str(job["kind"]),
                            "status": "processing",
                            "started_at_utc": datetime.now(timezone.utc).isoformat(),
                            "worker": worker_id,
                        }
                        cls._write_status_order.append(job_id)
                        cls._trim_write_status(
                            getattr(settings, "memory_write_job_status_limit", 2000)
                        )
                        try:
                            result = await cls._execute_durable_job_with_lease(
                                store=store,
                                job=job,
                                lease_seconds=lease_seconds,
                            )
                            if not store.mark_done(
                                job_id=job_id,
                                lease_owner=str(job.get("lease_owner", "")),
                                result=result,
                            ):
                                logging.getLogger(__name__).warning(
                                    "durable_job_lease_lost_before_done: %s", job_id
                                )
                                continue
                            # A completed durable write changes the local Lance
                            # corpus.  Clear short-lived retrieval caches before
                            # clients can observe a stale miss or old ranking.
                            cls._invalidate_memory_caches()
                            cls._write_stats["completed"] += 1
                            cls._user_write_stat(
                                str(job.get("user_id", "")), "completed"
                            )
                            cls._write_status_by_job_id[job_id] = {
                                "job_id": job_id,
                                "kind": str(job["kind"]),
                                "status": "done",
                                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                "worker": worker_id,
                                "result": result,
                            }
                        except CheckpointIntegrityError as exc:
                            if not store.quarantine_checkpoint(
                                job_id=job_id, lease_owner=str(job.get("lease_owner", "")), error=str(exc)
                            ):
                                logging.getLogger(__name__).warning(
                                    "durable_job_lease_lost_before_quarantine: %s", job_id
                                )
                                continue
                            logging.getLogger(__name__).error(
                                "durable_job_checkpoint_quarantined: %s: %s", job_id, exc
                            )
                            cls._write_stats["failed"] += 1
                            cls._user_write_stat(str(job.get("user_id", "")), "failed")
                            cls._write_status_by_job_id[job_id] = {
                                "job_id": job_id, "kind": str(job["kind"]),
                                "status": "quarantined", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                "worker": worker_id, "error": str(exc),
                            }
                        except Exception as exc:
                            status = store.mark_failed(
                                job_id=job_id,
                                lease_owner=str(job.get("lease_owner", "")),
                                error=str(exc),
                                retryable=True,
                                max_retries=max(1, int(settings.memory_write_max_retries)),
                                backoff_base_ms=max(
                                    50, int(settings.memory_write_retry_backoff_base_ms)
                                ),
                            )
                            if status.get("status") == "lease_lost":
                                logging.getLogger(__name__).warning(
                                    "durable_job_lease_lost_before_failure: %s", job_id
                                )
                                continue
                            if status.get("status") == "failed_retryable":
                                cls._write_stats["retryable_failures"] += 1
                                cls._user_write_stat(
                                    str(job.get("user_id", "")), "retryable_failures"
                                )
                            else:
                                cls._write_stats["failed"] += 1
                                cls._user_write_stat(str(job.get("user_id", "")), "failed")
                            cls._write_status_by_job_id[job_id] = {
                                "job_id": job_id,
                                "kind": str(job["kind"]),
                                "status": status.get("status", "failed_terminal"),
                                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                "worker": worker_id,
                                "error": str(exc),
                                "attempt_count": status.get("attempt_count"),
                            }
            except asyncio.CancelledError:
                return
            except Exception as _worker_err:
                logging.getLogger(__name__).warning(
                    "durable_worker_loop_error: %s", _worker_err, exc_info=True
                )
                await asyncio.sleep(0.2)

    @classmethod
    async def _execute_durable_job(cls, job: dict[str, Any]) -> dict[str, Any]:
        settings = cls._shared_settings
        vector_store = cls._shared_vector_store
        client_manager = cls._shared_client_manager
        if settings is None or vector_store is None or client_manager is None:
            raise RuntimeError("durable_worker_not_initialized")

        payload = job.get("payload", {})
        if not isinstance(payload, dict):
            raise RuntimeError("invalid_payload")
        kind = str(job.get("kind", ""))
        job_id = str(job.get("job_id", "")).strip()
        if not job_id:
            raise RuntimeError("job_id_missing_in_payload")
        user_id = str(payload.get("user_id", "")).strip()
        table_name = str(payload.get("table_name", "")).strip()
        if not table_name:
            raise RuntimeError("missing_table_name")

        user_store = cls._shared_user_store
        token_manager = cls._shared_token_manager
        if user_store is not None and token_manager is not None and user_id:
            user_row = user_store.get_user(user_id)
            if user_row is None:
                raise RuntimeError(f"user_not_found:{user_id}")
            api_key = token_manager.decrypt_api_key(
                user_row.openrouter_api_key_encrypted
            )
        elif user_store is None:
            raise RuntimeError("user_store_not_initialized")
        elif not user_id:
            raise RuntimeError("user_id_missing_in_payload")
        else:
            raise RuntimeError("token_manager_not_initialized")

        llm_client = client_manager.get_client(api_key)
        checkpoint_store = cls._durable_store
        lease_owner = str(job.get("lease_owner", ""))
        if checkpoint_store is None or not lease_owner:
            raise RuntimeError("durable_job_checkpoint_unavailable")

        if kind == "memory_store":
            entry = cls._build_raw_memory_entry(
                payload,
                entry_id=str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"simplemem:{user_id}:{job_id}:raw",
                    )
                ),
            )
            checkpoint_store.record_job_entries(
                job_id=job_id, lease_owner=lease_owner, table_name=table_name, entry_ids=[entry.entry_id]
            )
            embedding = await llm_client.create_bounded_semantic_embedding(
                entry.lossless_restatement
            )
            added = await vector_store.add_entries(
                table_name,
                [entry],
                [embedding],
            )
            return {
                "added": True,
                "processed": True,
                "entries_created": added,
                "message": "Stored exact raw memory entry",
            }

        builder = MemoryBuilder(
            llm_client=llm_client,
            vector_store=vector_store,
            table_name=table_name,
            window_size=settings.window_size,
            overlap_size=settings.overlap_size,
            temperature=settings.llm_temperature,
            max_retries=settings.llm_max_retries,
            entry_id_namespace=f"simplemem:{user_id}:{job_id}",
            checkpoint_loader=lambda window, input_hash: checkpoint_store.load_checkpoint(
                job_id=job_id, lease_owner=lease_owner, window_index=window, input_hash=input_hash
            ),
            checkpoint_saver=lambda window, input_hash, entries: checkpoint_store.save_checkpoint(
                job_id=job_id, lease_owner=lease_owner, window_index=window, input_hash=input_hash, entries=entries
            ),
            checkpoint_register=lambda entry_ids: checkpoint_store.record_job_entries(
                job_id=job_id, lease_owner=lease_owner, table_name=table_name, entry_ids=entry_ids
            ),
        )

        if kind == "memory_add":
            speaker = str(payload.get("speaker", "")).strip()
            content = str(payload.get("content", "")).strip()
            if not speaker or not content:
                raise RuntimeError("invalid_memory_add_payload")
            return await builder.add_dialogue(
                speaker=speaker,
                content=content,
                timestamp=payload.get("timestamp"),
            )

        if kind == "memory_add_batch":
            dialogues = payload.get("dialogues")
            if not isinstance(dialogues, list) or not dialogues:
                raise RuntimeError("invalid_memory_add_batch_payload")
            return await builder.add_dialogues(dialogues=dialogues)

        raise RuntimeError(f"unsupported_job_kind:{kind}")

    @classmethod
    async def _execute_durable_job_with_lease(
        cls, *, store: DurableJobStore, job: dict[str, Any], lease_seconds: int
    ) -> dict[str, Any]:
        """Renew a job lease while a remote/model-backed write is running."""
        job_id = str(job["job_id"])
        lease_owner = str(job.get("lease_owner", ""))
        # Jobs are leased as a batch but executed sequentially. A slow earlier
        # job can let a later batch member expire and be reclaimed. Reconfirm
        # ownership before starting any inference or storage side effect.
        if not store.renew_lease(
            job_id=job_id, lease_owner=lease_owner, lease_seconds=lease_seconds
        ):
            raise RuntimeError("durable_job_lease_lost_before_execution")
        stop = asyncio.Event()
        lease_lost = asyncio.Event()

        async def heartbeat() -> None:
            interval = max(1.0, float(lease_seconds) / 3.0)
            try:
                while not stop.is_set():
                    await asyncio.sleep(interval)
                    if stop.is_set():
                        return
                    if not store.renew_lease(
                        job_id=job_id,
                        lease_owner=lease_owner,
                        lease_seconds=lease_seconds,
                    ):
                        lease_lost.set()
                        return
            except asyncio.CancelledError:
                raise

        heartbeat_task = asyncio.create_task(
            heartbeat(), name=f"simplemem-lease-heartbeat-{job_id}"
        )
        try:
            result = await cls._execute_durable_job(job)
            if lease_lost.is_set():
                raise RuntimeError("durable_job_lease_lost_during_execution")
            return result
        finally:
            stop.set()
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)

    @classmethod
    def _trim_write_status(cls, limit: int) -> None:
        cap = max(100, int(limit))
        while len(cls._write_status_order) > cap:
            old = cls._write_status_order.popleft()
            cls._write_status_by_job_id.pop(old, None)

    def _get_retriever(self) -> Retriever:
        if not self._retriever:
            self._retriever = Retriever(
                llm_client=self.client_manager.get_client(self.api_key),
                vector_store=self.vector_store,
                table_name=self.user.table_name,
                semantic_top_k=self.settings.semantic_top_k,
                keyword_top_k=self.settings.keyword_top_k,
                enable_planning=self.settings.enable_planning,
                enable_reflection=self.settings.enable_reflection,
                enable_reranking=getattr(self.settings, "enable_reranking", True),
                rerank_candidate_cap=getattr(
                    self.settings, "rerank_candidate_cap", 32
                ),
                rerank_document_max_chars=getattr(
                    self.settings, "rerank_document_max_chars", 1200
                ),
                max_reflection_rounds=self.settings.max_reflection_rounds,
                temperature=self.settings.llm_temperature,
            )
        return self._retriever

    def _get_answer_generator(self) -> AnswerGenerator:
        if not self._answer_generator:
            self._answer_generator = AnswerGenerator(
                llm_client=self.client_manager.get_client(self.api_key),
                temperature=self.settings.llm_temperature,
                max_context_entries=self.settings.memory_query_max_context_entries,
                max_context_entry_chars=self.settings.memory_query_max_context_entry_chars,
                max_context_total_chars=self.settings.memory_query_max_context_total_chars,
                max_answer_tokens=self.settings.memory_query_answer_max_tokens,
            )
        return self._answer_generator

    async def _get_fastpath_client(self, timeout_s: float):
        client = MCPHandler._shared_fastpath_client
        if client is not None:
            return client
        import httpx

        client = httpx.AsyncClient(timeout=max(0.1, timeout_s))
        MCPHandler._shared_fastpath_client = client
        return client

    def _memory_backend_base_url(self) -> str:
        backend_url = str(
            getattr(self.settings, "memory_retrieve_backend_url", "") or ""
        ).strip()
        if not backend_url:
            return ""
        return re.sub(r"/search/?$", "", backend_url.rstrip("/"))

    def _uses_memory_backend_id(self, entry_id: str) -> bool:
        mem_id = str(entry_id or "").strip()
        return bool(re.match(r"^(sm|lg|la)-", mem_id))

    async def _memory_mutation_backend_call(
        self,
        *,
        action: str,
        entry_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        base_url = self._memory_backend_base_url()
        if not base_url:
            return {
                "ok": False,
                "error": "memory_backend_unconfigured",
                "entry_id": entry_id,
            }
        timeout_s = (
            float(getattr(self.settings, "memory_mutation_backend_timeout_ms", 3000))
            / 1000.0
        )
        client = await self._get_fastpath_client(timeout_s)
        body = {
            "memory_id": entry_id,
            "user_id": self.user.user_id,
            **payload,
        }
        response = await client.post(
            f"{base_url}/memory/{action}", json=body, timeout=timeout_s
        )
        response.raise_for_status()
        out = response.json()
        if isinstance(out, dict):
            out.setdefault("entry_id", entry_id)
            out.setdefault("memory_id", entry_id)
            return out
        return {"ok": True, "entry_id": entry_id, "memory_id": entry_id, "result": out}

    async def _memory_retrieve_fastpath(
        self,
        *,
        query: str,
        top_k: int,
        force_exact: bool = False,
    ) -> dict[str, Any] | None:
        backend_url = str(
            getattr(self.settings, "memory_retrieve_backend_url", "") or ""
        ).strip()
        if not backend_url:
            return None
        if (
            getattr(self.settings, "memory_retrieve_backend_global_only", True)
            and self.user.user_id != "global"
        ):
            return None

        metadata_keys = (
            "persons",
            "entities",
            "location",
            "topic",
            "smu_topic",
            "timestamp",
            "smu_timestamp",
            "created_at",
            "created_at_utc",
        )

        def _iter_rows(rows: list[Any]) -> list[dict[str, Any]]:
            flat: list[dict[str, Any]] = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                nested = row.get("results")
                if isinstance(nested, list):
                    for child in nested:
                        if isinstance(child, dict):
                            flat.append(child)
                    continue
                flat.append(row)
            return flat

        def _row_to_result(row: dict[str, Any]) -> dict[str, Any]:
            metadata = row.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            smu_json = metadata.get("smu_json")
            smu_payload: dict[str, Any] = {}
            if isinstance(smu_json, str) and smu_json.strip():
                try:
                    parsed = json.loads(smu_json)
                    if isinstance(parsed, dict):
                        smu_payload = parsed
                except Exception:
                    smu_payload = {}
            topic = (
                metadata.get("smu_topic")
                or metadata.get("topic")
                or smu_payload.get("topic")
                or row.get("source")
            )
            timestamp = (
                metadata.get("timestamp")
                or metadata.get("smu_timestamp")
                or row.get("created_at_utc")
                or metadata.get("created_at_utc")
                or row.get("created_at")
            )
            persons = metadata.get("persons")
            if not isinstance(persons, list):
                persons = (
                    smu_payload.get("persons")
                    if isinstance(smu_payload.get("persons"), list)
                    else []
                )
            entities = metadata.get("entities")
            if not isinstance(entities, list):
                entities = (
                    smu_payload.get("entities")
                    if isinstance(smu_payload.get("entities"), list)
                    else []
                )
            content = (
                row.get("content")
                or row.get("memory")
                or smu_payload.get("lossless_restatement")
                or ""
            )
            return {
                "memory_id": row.get("memory_id") or row.get("id"),
                "entry_id": row.get("entry_id") or row.get("memory_id") or row.get("id"),
                "content": str(content or ""),
                "content_sha256": hashlib.sha256(
                    str(content or "").encode("utf-8")
                ).hexdigest(),
                "timestamp": timestamp,
                "location": metadata.get("location"),
                "persons": persons,
                "entities": entities,
                "topic": topic,
                "source": str(row.get("source", "") or ""),
                "metadata_keys": [k for k in metadata_keys if k in metadata],
            }

        try:
            timeout_s = (
                float(
                    getattr(self.settings, "memory_retrieve_backend_timeout_ms", 3000)
                )
                / 1000.0
            )
            client = await self._get_fastpath_client(timeout_s)
            response = await client.post(
                backend_url,
                json={
                    "query": query,
                    "limit": top_k,
                    "user_id": self.user.user_id,
                    "force_exact": force_exact,
                },
                timeout=timeout_s,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            error = "memory_backend_unavailable"
            try:
                body = exc.response.json()
            except ValueError:
                body = None
            detail = body.get("detail") if isinstance(body, dict) else None
            if isinstance(detail, dict) and detail.get("error") == "semantic_refresh_pending":
                error = "semantic_refresh_pending"
            logging.getLogger(__name__).warning("fastpath_unavailable: HTTP %s", exc.response.status_code)
            raise MemoryBackendUnavailable(error) from exc
        except httpx.TimeoutException as exc:
            logging.getLogger(__name__).warning("fastpath_timeout")
            raise MemoryBackendUnavailable("memory_backend_timeout") from exc
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            logging.getLogger(__name__).warning("fastpath_unavailable: %s", type(exc).__name__)
            raise MemoryBackendUnavailable("memory_backend_unavailable") from exc

        if not isinstance(payload, dict):
            raise MemoryBackendUnavailable("memory_backend_unavailable")
        if payload.get("search_mode") == "semantic_refresh_pending":
            raise MemoryBackendUnavailable("semantic_refresh_pending")
        rows = payload.get("results")
        if payload.get("gated") or payload.get("status", "ok") != "ok" or not isinstance(rows, list):
            raise MemoryBackendUnavailable("memory_backend_unavailable")
        flat_rows = _iter_rows(rows)

        return {
            "query": query,
            "results": [_row_to_result(row) for row in flat_rows[:top_k]],
            "total": int(
                payload.get("total_available", len(flat_rows)) or len(flat_rows)
            ),
        }

    @staticmethod
    def _normalize_retrieve_query(query: str) -> str:
        return re.sub(r"\s+", " ", str(query or "").strip().lower())

    @staticmethod
    def _local_entry_to_retrieval_result(
        entry: MemoryEntry, *, include_metadata: bool = False
    ) -> dict[str, Any]:
        result = {
            "entry_id": entry.entry_id,
            "content": entry.lossless_restatement,
            "content_sha256": MultiTenantVectorStore.content_sha256(
                entry.lossless_restatement
            ),
            "timestamp": entry.timestamp,
            "location": entry.location,
            "persons": entry.persons,
            "entities": entry.entities,
            "topic": entry.topic,
        }
        if include_metadata:
            result["metadata"] = dict(entry.metadata)
        return result

    @staticmethod
    def _retrieval_result_identity(result: dict[str, Any]) -> str:
        entry_id = str(result.get("entry_id") or result.get("memory_id") or "").strip()
        if entry_id:
            return f"id:{entry_id}"
        # Backends occasionally omit stable IDs.  Keep an exact duplicate from
        # appearing twice while still preserving distinct source records.
        raw = "\x00".join(
            (
                str(result.get("content") or ""),
                str(result.get("location") or ""),
            )
        )
        return "content:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def _merge_retrieval_results(
        cls,
        *,
        query: str,
        local_entries: list[MemoryEntry],
        fastpath: dict[str, Any] | None,
        top_k: int,
    ) -> dict[str, Any]:
        """Keep freshly committed local records visible alongside backend hits."""
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        candidates = [
            *(cls._local_entry_to_retrieval_result(entry) for entry in local_entries),
            *(
                item
                for item in ((fastpath or {}).get("results") or [])
                if isinstance(item, dict)
            ),
        ]
        for item in candidates:
            identity = cls._retrieval_result_identity(item)
            if identity in seen:
                continue
            seen.add(identity)
            merged.append(item)
            if len(merged) >= top_k:
                break
        return {"query": query, "results": merged, "total": len(merged)}

    async def _memory_retrieve_exact(
        self, *, query: str, top_k: int
    ) -> dict[str, Any]:
        """Resolve an ID without allowing semantic matches to masquerade as exact."""
        local_entry = await self.vector_store.get_entry(
            self.user.table_name, query
        )
        if local_entry is not None:
            return {
                "query": query,
                "results": [
                    self._local_entry_to_retrieval_result(
                        local_entry, include_metadata=True
                    )
                ],
                "total": 1,
            }

        # The shared backend may own records written by another process.  Its
        # force_exact flag is advisory on older deployments, so filter the
        # normalized rows here and return no semantic fallback on a miss.
        fastpath = await self._memory_retrieve_fastpath(
            query=query,
            top_k=top_k,
            force_exact=True,
        )
        exact_results = [
            row
            for row in ((fastpath or {}).get("results") or [])
            if isinstance(row, dict)
            and str(row.get("entry_id") or row.get("memory_id") or "").strip()
            == query
        ][:top_k]
        return {
            "query": query,
            "results": exact_results,
            "total": len(exact_results),
        }

    @classmethod
    def _retrieve_negative_cache_get(
        cls,
        *,
        key: str,
        ttl_ms: int,
    ) -> dict[str, Any] | None:
        row = cls._retrieve_negative_cache.get(key)
        if row is None:
            return None
        cached_at, payload = row
        if (time.time() - cached_at) * 1000.0 > max(100, ttl_ms):
            cls._retrieve_negative_cache.pop(key, None)
            return None
        return dict(payload)

    @classmethod
    def _retrieve_negative_cache_put(
        cls,
        *,
        key: str,
        payload: dict[str, Any],
        max_entries: int,
    ) -> None:
        cls._retrieve_negative_cache[key] = (time.time(), dict(payload))
        cls._retrieve_negative_cache_order.append(key)
        limit = max(32, max_entries)
        while len(cls._retrieve_negative_cache_order) > limit:
            victim = cls._retrieve_negative_cache_order.popleft()
            cls._retrieve_negative_cache.pop(victim, None)

    @classmethod
    def _retrieve_cache_get(
        cls,
        *,
        key: str,
        ttl_ms: int,
    ) -> dict[str, Any] | None:
        row = cls._retrieve_cache.get(key)
        if row is None:
            return None
        cached_at, payload = row
        if (time.time() - cached_at) * 1000.0 > max(100, ttl_ms):
            cls._retrieve_cache.pop(key, None)
            return None
        return dict(payload)

    @classmethod
    def _retrieve_cache_put(
        cls,
        *,
        key: str,
        payload: dict[str, Any],
        max_entries: int,
    ) -> None:
        cls._retrieve_cache[key] = (time.time(), dict(payload))
        cls._retrieve_cache_order.append(key)
        limit = max(32, max_entries)
        while len(cls._retrieve_cache_order) > limit:
            victim = cls._retrieve_cache_order.popleft()
            cls._retrieve_cache.pop(victim, None)

    @classmethod
    def _query_cache_get(
        cls,
        *,
        key: str,
        ttl_ms: int,
    ) -> dict[str, Any] | None:
        row = cls._query_cache.get(key)
        if row is None:
            return None
        cached_at, payload = row
        if (time.time() - cached_at) * 1000.0 > max(100, ttl_ms):
            cls._query_cache.pop(key, None)
            return None
        return dict(payload)

    @classmethod
    def _query_cache_put(
        cls,
        *,
        key: str,
        payload: dict[str, Any],
        max_entries: int,
    ) -> None:
        cls._query_cache[key] = (time.time(), dict(payload))
        cls._query_cache_order.append(key)
        limit = max(32, max_entries)
        while len(cls._query_cache_order) > limit:
            victim = cls._query_cache_order.popleft()
            cls._query_cache.pop(victim, None)

    @classmethod
    def _invalidate_memory_caches(cls) -> None:
        cls._memory_cache_generation += 1
        cls._retrieve_cache.clear()
        cls._retrieve_cache_order.clear()
        cls._retrieve_negative_cache.clear()
        cls._retrieve_negative_cache_order.clear()
        cls._query_cache.clear()
        cls._query_cache_order.clear()

    @staticmethod
    def _string_list_arg(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        text = str(value).strip()
        if not text:
            return []
        return [part.strip() for part in text.split(",") if part.strip()]

    @staticmethod
    def _canonical_metadata_json(value: Any) -> str:
        if value is None:
            value = {}
        if not isinstance(value, dict):
            raise ValueError("memory_store metadata must be an object")
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("memory_store metadata must be JSON serializable") from exc

    @staticmethod
    def _derive_keywords_for_memory_store(
        args: dict[str, Any], content: str
    ) -> list[str]:
        keywords: list[str] = []
        for key in ("category", "component", "source", "status", "confidence"):
            value = str(args.get(key, "") or "").strip().lower()
            if value:
                keywords.append(value)

        tags = args.get("tags", [])
        if isinstance(tags, list):
            for tag in tags:
                text = str(tag).strip().lower()
                if text:
                    keywords.append(text)

        keywords.extend(re.findall(r"[A-Za-z0-9_:/.-]{3,}", content.lower()))

        seen: set[str] = set()
        deduped: list[str] = []
        for keyword in keywords:
            if keyword not in seen:
                seen.add(keyword)
                deduped.append(keyword)
        return deduped[:64]

    @classmethod
    def _build_raw_memory_entry(
        cls, args: dict[str, Any], *, entry_id: str | None = None
    ) -> MemoryEntry:
        content = str(args.get("content", args.get("text", ""))).strip()
        if not content:
            raise RuntimeError("invalid_memory_store_payload")

        component = str(args.get("component", "") or "").strip()
        category = str(args.get("category", "") or "").strip()
        source = str(args.get("source", "") or "").strip()
        topic = component or category or source or "memory_store"
        pointer = str(args.get("pointer", "") or "").strip() or None
        timestamp = (
            str(args.get("timestamp", args.get("timestamp_utc", "")) or "").strip()
            or None
        )

        return MemoryEntry(
            entry_id=entry_id or str(uuid.uuid4()),
            lossless_restatement=content,
            keywords=cls._derive_keywords_for_memory_store(args, content),
            timestamp=timestamp,
            location=pointer,
            persons=[],
            entities=[],
            topic=topic,
            metadata=(
                dict(args.get("metadata", {}))
                if isinstance(args.get("metadata", {}), dict)
                else {}
            ),
        )

    def _compute_idempotency_key(self, *, kind: str, args: dict[str, Any]) -> str:
        provided = str(args.get("idempotency_key", "")).strip()
        if len(provided) > 256:
            raise ValueError("idempotency_key exceeds 256 characters")
        if provided:
            return provided
        if kind == "memory_store":
            core = {
                "user_id": self.user.user_id,
                "kind": kind,
                "content": str(args.get("content", args.get("text", ""))).strip(),
                "timestamp": str(
                    args.get("timestamp", args.get("timestamp_utc", "")) or ""
                ).strip(),
                "category": str(args.get("category", "") or "").strip(),
                "component": str(args.get("component", "") or "").strip(),
                "confidence": str(args.get("confidence", "") or "").strip(),
                "source": str(args.get("source", "") or "").strip(),
                "pointer": str(args.get("pointer", "") or "").strip(),
                "status": str(args.get("status", "") or "").strip(),
                "tags": self._string_list_arg(args.get("tags", [])),
                "metadata": self._canonical_metadata_json(args.get("metadata", {})),
            }
        elif kind == "memory_add":
            content = str(args.get("content", args.get("text", ""))).strip()
            core = {
                "user_id": self.user.user_id,
                "kind": kind,
                "speaker": str(args.get("speaker", args.get("role", "user"))).strip(),
                "content": content,
                "timestamp": str(args.get("timestamp", "") or "").strip(),
            }
        else:
            core = {
                "user_id": self.user.user_id,
                "kind": kind,
                "dialogues": args.get("dialogues", []),
            }
        raw = json.dumps(
            core, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()

    async def _enqueue_durable(
        self, *, kind: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        store = MCPHandler._durable_store
        if store is None:
            raise RuntimeError("durable_queue_unavailable")
        idem = self._compute_idempotency_key(kind=kind, args=args)

        if kind == "memory_store":
            content = str(args.get("content", args.get("text", ""))).strip()
            if not content:
                raise ValueError("memory_store requires content or text")
            max_chars = max(1024, int(self.settings.memory_write_max_content_chars))
            if len(content) > max_chars:
                raise ValueError(
                    f"memory_store content exceeds {max_chars} characters"
                )
            payload = {
                "content": content,
                "timestamp": args.get("timestamp", args.get("timestamp_utc")),
                "category": args.get("category"),
                "component": args.get("component"),
                "confidence": args.get("confidence"),
                "source": args.get("source"),
                "tags": args.get("tags", []),
                "pointer": args.get("pointer"),
                "status": args.get("status"),
                "metadata": dict(args.get("metadata", {})),
                "table_name": self.user.table_name,
                "user_id": self.user.user_id,
            }
        elif kind == "memory_add":
            speaker = (
                str(args.get("speaker", args.get("role", "user"))).strip() or "user"
            )
            content = str(args.get("content", args.get("text", ""))).strip()
            if not content:
                raise ValueError("memory_add requires content or text")
            max_chars = max(1024, int(self.settings.memory_write_max_content_chars))
            if len(content) > max_chars:
                raise ValueError(f"memory_add content exceeds {max_chars} characters")
            payload = {
                "speaker": speaker,
                "content": content,
                "timestamp": args.get("timestamp"),
                "table_name": self.user.table_name,
                "user_id": self.user.user_id,
            }
        else:
            dialogues = args.get("dialogues")
            if not isinstance(dialogues, list) or not dialogues:
                raise ValueError("memory_add_batch requires dialogues")
            max_items = max(1, int(self.settings.memory_write_max_batch_items))
            if len(dialogues) > max_items:
                raise ValueError(
                    f"memory_add_batch exceeds {max_items} dialogue items"
                )
            max_total = max(
                int(self.settings.memory_write_max_content_chars),
                int(self.settings.memory_write_max_batch_content_chars),
            )
            total_chars = 0
            normalized_dialogues = []
            for dialogue in dialogues:
                if not isinstance(dialogue, dict):
                    raise ValueError("memory_add_batch dialogue must be an object")
                content = str(dialogue.get("content", "")).strip()
                if not content:
                    raise ValueError("memory_add_batch dialogue content is required")
                total_chars += len(content)
                if total_chars > max_total:
                    raise ValueError(
                        f"memory_add_batch content exceeds {max_total} characters"
                    )
                normalized = dict(dialogue)
                normalized["content"] = content
                normalized_dialogues.append(normalized)
            payload = {
                "dialogues": normalized_dialogues,
                "table_name": self.user.table_name,
                "user_id": self.user.user_id,
            }

        payload_size = len(
            json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        max_payload_bytes = max(
            65536, int(self.settings.memory_write_max_payload_bytes)
        )
        if payload_size > max_payload_bytes:
            raise ValueError(
                f"{kind} payload exceeds {max_payload_bytes} bytes"
            )

        # Check and enqueue atomically with shutdown's readiness transition.
        with MCPHandler._durable_initialization_lock:
            if not MCPHandler._durable_runtime_ready or MCPHandler._service_lock_guard is None:
                raise DurableRuntimeUnavailable("simplemem_durable_runtime_not_ready")
            out = store.enqueue_or_get(
                user_id=self.user.user_id,
                kind=kind,
                idempotency_key=idem,
                payload=payload,
                max_inflight_writes=max(
                    10, int(self.settings.memory_queue_max_inflight_writes)
                ),
                max_global_inflight_writes=max(
                    10, int(self.settings.memory_queue_max_global_inflight_writes)
                ),
            )
        if out.get("accepted"):
            MCPHandler._write_stats["accepted"] += 1
            MCPHandler._user_write_stat(self.user.user_id, "accepted")
            job_id = str(out.get("job_id", ""))
            if job_id:
                MCPHandler._write_status_by_job_id[job_id] = {
                    "job_id": job_id,
                    "kind": kind,
                    "status": str(out.get("status", "queued")),
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "idempotency_key": idem,
                }
                MCPHandler._write_status_order.append(job_id)
                MCPHandler._trim_write_status(
                    getattr(self.settings, "memory_write_job_status_limit", 2000)
                )
        else:
            MCPHandler._write_stats["rejected_admission"] += 1
            MCPHandler._user_write_stat(self.user.user_id, "rejected_admission")
        return out

    async def _wait_for_job_completion(
        self, *, job_id: str, timeout_ms: int
    ) -> dict[str, Any]:
        store = MCPHandler._durable_store
        if store is None:
            return {"status": "unknown"}
        timeout_s = max(0.05, int(timeout_ms) / 1000.0)
        start = asyncio.get_running_loop().time()
        while True:
            job = store.get_job(job_id=job_id)
            if not job:
                return {"status": "missing"}
            status = str(job.get("status", "unknown"))
            if status in {"done", "failed_terminal", "quarantined"}:
                return job
            if (asyncio.get_running_loop().time() - start) >= timeout_s:
                return job
            await asyncio.sleep(0.05)

    async def _enter_read_gate(self) -> None:
        if MCPHandler._read_gate_lock is None:
            MCPHandler._read_gate_lock = asyncio.Lock()
        async with MCPHandler._read_gate_lock:
            read_limit = max(
                1,
                int(getattr(self.settings, "memory_queue_max_inflight_reads", 48)),
            )
            if MCPHandler._active_read_ops >= read_limit:
                MCPHandler._read_rejects += 1
                MCPHandler._user_read_reject(self.user.user_id)
                raise RuntimeError(
                    "memory_query_overloaded: read admission limit reached"
                )
            MCPHandler._active_read_ops += 1

    async def _exit_read_gate(self) -> None:
        if MCPHandler._read_gate_lock is None:
            return
        async with MCPHandler._read_gate_lock:
            MCPHandler._active_read_ops = max(0, MCPHandler._active_read_ops - 1)

    async def handle_message(self, message: str) -> str:
        try:
            data = json.loads(message)
            if not isinstance(data, dict):
                return json.dumps(
                    JsonRpcResponse(
                        error={"code": -32600, "message": "Invalid Request"}
                    ).to_dict()
                )
            request = JsonRpcRequest(
                jsonrpc=data.get("jsonrpc", ""),
                method=data.get("method", ""),
                id=data.get("id"),
                params=data.get("params", {}),
            )
            if request.jsonrpc != "2.0" or not isinstance(request.method, str) or not request.method:
                return json.dumps(
                    JsonRpcResponse(
                        id=request.id,
                        error={"code": -32600, "message": "Invalid Request"},
                    ).to_dict()
                )
            if request.params is not None and not isinstance(request.params, dict):
                return json.dumps(
                    JsonRpcResponse(
                        id=request.id,
                        error={"code": -32602, "message": "Invalid params"},
                    ).to_dict()
                )
            with MCPHandler._durable_initialization_lock:
                if (
                    not MCPHandler._durable_runtime_ready
                    or MCPHandler._service_lock_guard is None
                    or MCPHandler._runtime_drained is None
                    or MCPHandler._runtime_event_loop is not asyncio.get_running_loop()
                ):
                    return json.dumps(JsonRpcResponse(
                        id=request.id,
                        error={"code": -32000, "message": "simplemem_durable_runtime_not_ready", "data": {"retryable": True}},
                    ).to_dict())
                MCPHandler._active_runtime_requests += 1
                MCPHandler._runtime_drained.clear()
            try:
                response = await self._dispatch(request)
                return json.dumps(response.to_dict(), ensure_ascii=False)
            finally:
                with MCPHandler._durable_initialization_lock:
                    MCPHandler._active_runtime_requests -= 1
                    if MCPHandler._active_runtime_requests == 0:
                        MCPHandler._runtime_drained.set()
        except json.JSONDecodeError as exc:
            return json.dumps(
                JsonRpcResponse(
                    error={"code": -32700, "message": f"Parse error: {exc}"}
                ).to_dict()
            )
        except ValueError as exc:
            return json.dumps(
                JsonRpcResponse(
                    id=request.id,
                    error={"code": -32602, "message": str(exc)},
                ).to_dict()
            )
        except Exception:
            return json.dumps(
                JsonRpcResponse(
                    error={"code": -32603, "message": "Internal error"}
                ).to_dict()
            )

    async def _dispatch(self, request: JsonRpcRequest) -> JsonRpcResponse:
        handlers = {
            "initialize": self._handle_initialize,
            "initialized": self._handle_initialized,
            "ping": self._handle_ping,
            "tools/list": self._handle_tools_list,
            "tools/call": self._handle_tools_call,
            "resources/list": self._handle_resources_list,
            "resources/read": self._handle_resources_read,
        }
        handler = handlers.get(request.method)
        if not handler:
            return JsonRpcResponse(
                id=request.id,
                error={
                    "code": -32601,
                    "message": f"Method not found: {request.method}",
                },
            )
        try:
            result = await handler(request.params or {})
            return JsonRpcResponse(id=request.id, result=result)
        except ValueError as exc:
            return JsonRpcResponse(
                id=request.id,
                error={"code": -32602, "message": str(exc)},
            )
        except Exception:
            return JsonRpcResponse(
                id=request.id, error={"code": -32603, "message": "Internal error"}
            )

    async def _handle_initialize(self, params: dict) -> dict:
        self.initialized = True
        return {
            "protocolVersion": MCP_VERSION,
            "capabilities": {"tools": {}, "resources": {}},
            "serverInfo": {
                "name": SERVER_NAME,
                "version": SERVER_VERSION,
                "description": "SimpleMem durable memory system with idempotent queued writes and adaptive retrieval.",
            },
            "instructions": (
                "Use memory_store for durable single-entry writes (memory_add is a legacy alias). "
                "Use memory_add_batch for durable batch writes. "
                "Use memory_delete and memory_update for targeted single-memory mutation. "
                "Use memory_cleanup_expired only to obtain a bounded receipt for expired temporary review evidence. "
                "Writes are accepted only after durable enqueue and return a job_id. "
                "Use memory_job_status for completion state."
            ),
        }

    async def _handle_initialized(self, params: dict) -> dict:
        return {}

    async def _handle_ping(self, params: dict) -> dict:
        return {}

    async def _handle_tools_list(self, params: dict) -> dict:
        return {
            "tools": [
                {
                    "name": "memory_store",
                    "description": "Canonical durable write entrypoint for storing one memory entry.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "user_id": {
                                "type": "string",
                                "description": "Optional; ignored in authenticated mode",
                            },
                            "speaker": {
                                "type": "string",
                                "description": "Optional explicit speaker/agent label",
                            },
                            "role": {
                                "type": "string",
                                "description": "Alias of speaker",
                            },
                            "content": {
                                "type": "string",
                                "description": "Durable memory content",
                            },
                            "text": {
                                "type": "string",
                                "description": "Alias of content for compatibility",
                            },
                            "timestamp": {
                                "type": "string",
                                "description": "ISO timestamp",
                            },
                            "timestamp_utc": {
                                "type": "string",
                                "description": "Alias of timestamp",
                            },
                            "category": {"type": "string"},
                            "component": {"type": "string"},
                            "confidence": {"type": "string"},
                            "source": {"type": "string"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                            "pointer": {"type": "string"},
                            "status": {"type": "string"},
                            "metadata": {
                                "type": "object",
                                "description": "Optional metadata passthrough",
                            },
                            "sync": {
                                "type": "boolean",
                                "description": "Wait briefly for completion after durable accept",
                            },
                            "idempotency_key": {
                                "type": "string",
                                "description": "Optional idempotency key; at most 256 characters after trimming whitespace",
                            },
                        },
                        "required": ["content"],
                    },
                },
                {
                    "name": "memory_add",
                    "description": "Legacy alias of memory_store. Durably enqueue a single dialogue for memory extraction and indexing.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "user_id": {
                                "type": "string",
                                "description": "Optional; ignored in authenticated mode",
                            },
                            "speaker": {
                                "type": "string",
                                "description": "Speaker name (defaults to 'user')",
                            },
                            "role": {
                                "type": "string",
                                "description": "Alias of speaker",
                            },
                            "content": {
                                "type": "string",
                                "description": "Dialogue content",
                            },
                            "text": {
                                "type": "string",
                                "description": "Alias of content for compatibility",
                            },
                            "metadata": {
                                "type": "object",
                                "description": "Optional metadata passthrough",
                            },
                            "timestamp": {
                                "type": "string",
                                "description": "ISO timestamp",
                            },
                            "sync": {
                                "type": "boolean",
                                "description": "Wait briefly for completion after durable accept",
                            },
                            "idempotency_key": {
                                "type": "string",
                                "description": "Optional idempotency key; at most 256 characters after trimming whitespace",
                            },
                        },
                        "required": [],
                    },
                },
                {
                    "name": "memory_add_batch",
                    "description": "Durably enqueue a batch of dialogues for background processing.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "dialogues": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "speaker": {"type": "string"},
                                        "content": {"type": "string"},
                                        "timestamp": {"type": "string"},
                                    },
                                    "required": ["speaker", "content"],
                                },
                            },
                            "sync": {
                                "type": "boolean",
                                "description": "Wait briefly for completion after durable accept",
                            },
                            "idempotency_key": {
                                "type": "string",
                                "description": "Optional idempotency key; at most 256 characters after trimming whitespace",
                            },
                        },
                        "required": ["dialogues"],
                    },
                },
                {
                    "name": "memory_job_status",
                    "description": "Return status for a previously accepted durable write job.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"job_id": {"type": "string"}},
                        "required": ["job_id"],
                    },
                },
                {
                    "name": "memory_query",
                    "description": "Query stored memories and synthesize answer.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "user_id": {
                                "type": "string",
                                "description": "Optional; ignored in authenticated mode",
                            },
                            "question": {"type": "string", "description": "Query text"},
                            "query": {
                                "type": "string",
                                "description": "Alias of question for compatibility",
                            },
                            "enable_reflection": {"type": "boolean"},
                            "enable_planning": {"type": "boolean"},
                            "limit": {
                                "type": "integer",
                                "description": "Alias of top_k",
                            },
                            "top_k": {"type": "integer"},
                        },
                        "required": [],
                    },
                },
                {
                    "name": "memory_retrieve",
                    "description": "Retrieve relevant memory entries without synthesis.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "user_id": {
                                "type": "string",
                                "description": "Optional; ignored in authenticated mode",
                            },
                            "query": {"type": "string"},
                            "force_exact": {
                                "type": "boolean",
                                "default": False,
                                "description": "Resolve query as an exact memory or entry ID; return no semantic substitutes on a miss.",
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Alias of top_k",
                            },
                            "top_k": {"type": "integer"},
                        },
                        "required": ["query"],
                    },
                },
                {
                    "name": "memory_delete",
                    "description": (
                        "Compare-and-delete one memory by entry_id or memory_id. "
                        "expected_content_sha256 must match the current UTF-8 content bytes."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "entry_id": {
                                "type": "string",
                                "description": "Memory entry ID returned by memory_retrieve",
                            },
                            "memory_id": {
                                "type": "string",
                                "description": "Alias of entry_id",
                            },
                            "expected_content_sha256": {
                                "type": "string",
                                "pattern": "^[0-9a-fA-F]{64}$",
                                "description": (
                                    "SHA-256 of the exact UTF-8 content bytes returned "
                                    "by memory_retrieve"
                                ),
                            },
                        },
                        "required": [],
                    },
                },
                {
                    "name": "memory_update",
                    "description": "Update one memory by entry_id or memory_id. Pass content/text for the memory body and optional simple metadata fields.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "entry_id": {
                                "type": "string",
                                "description": "Memory entry ID returned by memory_retrieve",
                            },
                            "memory_id": {
                                "type": "string",
                                "description": "Alias of entry_id",
                            },
                            "content": {
                                "type": "string",
                                "description": "Replacement memory content",
                            },
                            "text": {
                                "type": "string",
                                "description": "Alias of content",
                            },
                            "keywords": {"type": "array", "items": {"type": "string"}},
                            "timestamp": {"type": "string"},
                            "location": {"type": "string"},
                            "persons": {"type": "array", "items": {"type": "string"}},
                            "entities": {"type": "array", "items": {"type": "string"}},
                            "topic": {"type": "string"},
                        },
                        "required": [],
                    },
                },
                {
                    "name": "memory_cleanup_expired",
                    "description": "Delete only expired, verified, non-canonical temporary review evidence for the authenticated user and return exact-ID receipts.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "limit": {
                                "type": "integer",
                                "description": "Optional bounded maximum records to inspect and delete",
                            }
                        },
                    },
                },
                {
                    "name": "memory_stats",
                    "description": "Return memory and queue statistics.",
                    "inputSchema": {"type": "object", "properties": {}},
                },
            ]
        }

    async def _handle_tools_call(self, params: dict) -> dict:
        name = params.get("name", "")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ValueError("tools/call arguments must be an object")
        handlers = {
            "memory_store": self._tool_memory_store,
            "memory_add": self._tool_memory_add,
            "memory_add_batch": self._tool_memory_add_batch,
            "memory_job_status": self._tool_memory_job_status,
            "memory_query": self._tool_memory_query,
            "memory_retrieve": self._tool_memory_retrieve,
            "memory_delete": self._tool_memory_delete,
            "memory_update": self._tool_memory_update,
            "memory_cleanup_expired": self._tool_memory_cleanup_expired,
            "memory_stats": self._tool_memory_stats,
        }
        handler = handlers.get(name)
        if not handler:
            raise ValueError(f"Unknown tool: {name}")
        try:
            result = await handler(arguments)
        except (MemoryBackendUnavailable, DurableRuntimeUnavailable) as exc:
            payload = {
                "error": str(exc),
                "retryable": True,
                "gated": True,
            }
            if isinstance(exc, MemoryBackendUnavailable):
                payload.update(exc.details)
            payload["error"] = str(exc)
            payload["retryable"] = True
            payload["gated"] = True
            return {
                "isError": True,
                "content": [{
                    "type": "text",
                    "text": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                }],
            }
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        result, ensure_ascii=False, separators=(",", ":")
                    ),
                }
            ]
        }

    def _normalize_memory_store_args(self, args: dict[str, Any]) -> dict[str, Any]:
        content = str(args.get("content", args.get("text", ""))).strip()
        if not content:
            raise ValueError("memory_store requires content or text")
        max_chars = max(1024, int(self.settings.memory_write_max_content_chars))
        if len(content) > max_chars:
            raise ValueError(f"memory_store content exceeds {max_chars} characters")

        speaker = (
            str(args.get("speaker", "")).strip()
            or str(args.get("role", "")).strip()
            or str(args.get("agent", "")).strip()
            or str(args.get("source", "")).strip()
            or "runner"
        )

        normalized = dict(args)
        normalized["speaker"] = speaker
        normalized["content"] = content

        max_metadata_chars = max(
            256, int(self.settings.memory_write_max_metadata_chars)
        )
        metadata_json = self._canonical_metadata_json(args.get("metadata", {}))
        if len(metadata_json) > max_metadata_chars:
            raise ValueError(
                f"memory_store metadata exceeds {max_metadata_chars} characters"
            )
        normalized["metadata"] = json.loads(metadata_json)
        for key in (
            "category",
            "component",
            "source",
            "status",
            "confidence",
            "pointer",
            "timestamp",
            "timestamp_utc",
        ):
            value = str(args.get(key, "") or "").strip()
            if len(value) > max_metadata_chars:
                raise ValueError(
                    f"memory_store {key} exceeds {max_metadata_chars} characters"
                )
            if value:
                normalized[key] = value
        tags = self._string_list_arg(args.get("tags", []))
        if len(tags) > 64 or any(len(tag) > 256 for tag in tags):
            raise ValueError("memory_store tags exceed the allowed limit")
        normalized["tags"] = tags

        timestamp = str(
            args.get("timestamp", args.get("timestamp_utc", "")) or ""
        ).strip()
        if timestamp:
            normalized["timestamp"] = timestamp

        return normalized

    async def _tool_memory_store(self, args: dict) -> dict:
        normalized = self._normalize_memory_store_args(args)
        queued = await self._enqueue_durable(kind="memory_store", args=normalized)
        if not queued.get("accepted"):
            return {
                "accepted": False,
                "durable": False,
                "status": "rejected_overloaded",
                "reason": queued.get("reason", "memory_write_admission_limit"),
                "retryable": bool(queued.get("retryable", True)),
            }

        out = {
            "accepted": True,
            "durable": True,
            "status": str(queued.get("status", "queued")),
            "job_id": str(queued.get("job_id", "")),
            "idempotency_key": str(queued.get("idempotency_key", "")),
            "existing": bool(queued.get("existing", False)),
        }

        if out["status"] == "quarantined":
            out["error"] = queued.get("last_error")
            out["retryable"] = False

        force_sync = bool(args.get("sync", False)) or (
            not bool(self.settings.memory_add_async_default)
        )
        if not force_sync:
            return out

        waited = await self._wait_for_job_completion(
            job_id=out["job_id"],
            timeout_ms=max(50, int(self.settings.memory_sync_wait_timeout_ms)),
        )
        status = str(waited.get("status", "processing"))
        if status == "done":
            out["status"] = "done"
            out["result"] = waited.get("result")
        elif status in {"failed_terminal", "quarantined"}:
            out["status"] = status
            out["error"] = waited.get("last_error")
            if status == "quarantined":
                out["retryable"] = False
        else:
            out["status"] = "accepted_processing"
        return out

    async def _tool_memory_add(self, args: dict) -> dict:
        queued = await self._enqueue_durable(kind="memory_add", args=args)
        if not queued.get("accepted"):
            return {
                "accepted": False,
                "durable": False,
                "status": "rejected_overloaded",
                "reason": queued.get("reason", "memory_write_admission_limit"),
                "retryable": bool(queued.get("retryable", True)),
            }

        out = {
            "accepted": True,
            "durable": True,
            "status": str(queued.get("status", "queued")),
            "job_id": str(queued.get("job_id", "")),
            "idempotency_key": str(queued.get("idempotency_key", "")),
            "existing": bool(queued.get("existing", False)),
        }

        if out["status"] == "quarantined":
            out["error"] = queued.get("last_error")
            out["retryable"] = False

        force_sync = bool(args.get("sync", False)) or (
            not bool(self.settings.memory_add_async_default)
        )
        if not force_sync:
            return out

        waited = await self._wait_for_job_completion(
            job_id=out["job_id"],
            timeout_ms=max(50, int(self.settings.memory_sync_wait_timeout_ms)),
        )
        status = str(waited.get("status", "processing"))
        if status == "done":
            out["status"] = "done"
            out["result"] = waited.get("result")
        elif status in {"failed_terminal", "quarantined"}:
            out["status"] = status
            out["error"] = waited.get("last_error")
            if status == "quarantined":
                out["retryable"] = False
        else:
            out["status"] = "accepted_processing"
        return out

    async def _tool_memory_add_batch(self, args: dict) -> dict:
        queued = await self._enqueue_durable(kind="memory_add_batch", args=args)
        if not queued.get("accepted"):
            return {
                "accepted": False,
                "durable": False,
                "status": "rejected_overloaded",
                "reason": queued.get("reason", "memory_write_admission_limit"),
                "retryable": bool(queued.get("retryable", True)),
            }

        out = {
            "accepted": True,
            "durable": True,
            "status": str(queued.get("status", "queued")),
            "job_id": str(queued.get("job_id", "")),
            "idempotency_key": str(queued.get("idempotency_key", "")),
            "existing": bool(queued.get("existing", False)),
        }

        if out["status"] == "quarantined":
            out["error"] = queued.get("last_error")
            out["retryable"] = False

        force_sync = bool(args.get("sync", False)) or (
            not bool(self.settings.memory_add_async_default)
        )
        if not force_sync:
            return out

        waited = await self._wait_for_job_completion(
            job_id=out["job_id"],
            timeout_ms=max(50, int(self.settings.memory_sync_wait_timeout_ms)),
        )
        status = str(waited.get("status", "processing"))
        if status == "done":
            out["status"] = "done"
            out["result"] = waited.get("result")
        elif status in {"failed_terminal", "quarantined"}:
            out["status"] = status
            out["error"] = waited.get("last_error")
            if status == "quarantined":
                out["retryable"] = False
        else:
            out["status"] = "accepted_processing"
        return out

    async def _tool_memory_job_status(self, args: dict) -> dict:
        job_id = str(args.get("job_id", "")).strip()
        if not job_id:
            return {"found": False, "error": "job_id_required"}
        store = MCPHandler._durable_store
        if store is None:
            return {"found": False, "error": "durable_queue_unavailable"}
        row = store.get_job(job_id=job_id)
        if not row:
            return {"found": False, "job_id": job_id}
        if row.get("user_id") != self.user.user_id:
            return {"found": False, "job_id": job_id}
        return {"found": True, **row}

    async def _tool_memory_query(self, args: dict) -> dict:
        question = str(args.get("question", args.get("query", ""))).strip()
        if not question:
            raise ValueError("memory_query requires question or query")
        question_limit = max(256, int(self.settings.memory_query_max_question_chars))
        if len(question) > question_limit:
            raise ValueError(
                f"memory_query question exceeds {question_limit} characters"
            )
        requested_top_k = args.get(
            "top_k", args.get("limit", self.settings.memory_query_default_top_k)
        )
        try:
            requested_top_k = int(requested_top_k)
        except Exception:
            requested_top_k = self.settings.memory_query_default_top_k
        top_k = max(1, min(requested_top_k, self.settings.memory_query_max_top_k))
        enable_reflection = bool(
            args.get("enable_reflection", self.settings.enable_reflection)
        )
        enable_planning = bool(
            args.get("enable_planning", self.settings.enable_planning)
        )
        cache_key = (
            f"{self.user.user_id}|{top_k}|{int(enable_reflection)}|"
            f"{int(enable_planning)}|{self._normalize_retrieve_query(question)}"
        )
        cache_ttl_ms = int(
            getattr(self.settings, "memory_query_result_cache_ttl_ms", 4000)
        )
        cache_limit = int(
            getattr(self.settings, "memory_query_result_cache_entries", 256)
        )
        cached = self._query_cache_get(key=cache_key, ttl_ms=cache_ttl_ms)
        if cached is not None:
            return cached
        inflight = MCPHandler._query_inflight.get(cache_key)
        if inflight is not None:
            return dict(await asyncio.shield(inflight))
        loop = asyncio.get_running_loop()
        owner_future: asyncio.Future = loop.create_future()
        cache_generation = MCPHandler._memory_cache_generation
        MCPHandler._add_inflight(
            MCPHandler._query_inflight,
            MCPHandler._query_inflight_ts,
            cache_key,
            owner_future,
            preserve_pending=True,
        )

        gate_entered = False
        try:
            await self._enter_read_gate()
            gate_entered = True
            generator = self._get_answer_generator()
            retriever = self._get_retriever()
            contexts = await retriever.retrieve(
                query=question,
                enable_reflection=enable_reflection,
                enable_planning=enable_planning,
                top_k=top_k,
            )
            contexts = contexts[:top_k]

            answer_result = await generator.generate_answer(query=question, contexts=contexts)
            result = {
                "question": question,
                "answer": answer_result.get("answer", ""),
                "reasoning": answer_result.get("reasoning", ""),
                "confidence": answer_result.get("confidence", "low"),
                "contexts_used": len(contexts),
                "top_k": top_k,
            }
            if cache_generation == MCPHandler._memory_cache_generation:
                self._query_cache_put(
                    key=cache_key,
                    payload=result,
                    max_entries=cache_limit,
                )
            owner_future.set_result(dict(result))
            return result
        except asyncio.CancelledError:
            owner_future.cancel()
            raise
        except Exception as exc:
            owner_future.set_exception(exc)
            owner_future.exception()
            raise
        finally:
            current = MCPHandler._query_inflight.get(cache_key)
            if current is owner_future:
                MCPHandler._remove_inflight(
                    MCPHandler._query_inflight,
                    MCPHandler._query_inflight_ts,
                    cache_key,
                    owner_future,
                )
            if gate_entered:
                await self._exit_read_gate()

    async def _tool_memory_retrieve(self, args: dict) -> dict:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("memory_retrieve requires query")
        query_limit = max(256, int(self.settings.memory_retrieve_max_query_chars))
        if len(query) > query_limit:
            raise ValueError(f"memory_retrieve query exceeds {query_limit} characters")
        try:
            requested_top_k = int(args.get("top_k", args.get("limit", 10)))
        except (TypeError, ValueError):
            requested_top_k = 10
        top_k = max(
            1,
            min(
                requested_top_k,
                max(1, int(self.settings.memory_retrieve_max_top_k)),
            ),
        )
        force_exact = args.get("force_exact", False)
        if not isinstance(force_exact, bool):
            raise ValueError("memory_retrieve force_exact must be a boolean")
        retrieve_cache_ttl_ms = int(
            getattr(self.settings, "memory_retrieve_result_cache_ttl_ms", 2000)
        )
        retrieve_cache_limit = int(
            getattr(self.settings, "memory_retrieve_result_cache_entries", 512)
        )
        negative_cache_ttl_ms = int(
            getattr(self.settings, "memory_retrieve_negative_cache_ttl_ms", 3000)
        )
        negative_cache_limit = int(
            getattr(self.settings, "memory_retrieve_negative_cache_entries", 512)
        )
        cache_key = (
            f"{self.user.user_id}|{top_k}|exact={int(force_exact)}|{self._normalize_retrieve_query(query)}"
        )
        cached_result = self._retrieve_cache_get(
            key=cache_key, ttl_ms=retrieve_cache_ttl_ms
        )
        if cached_result is not None:
            return cached_result
        cached_empty = self._retrieve_negative_cache_get(
            key=cache_key, ttl_ms=negative_cache_ttl_ms
        )
        if cached_empty is not None:
            return cached_empty
        inflight = MCPHandler._retrieve_inflight.get(cache_key)
        if inflight is not None:
            return dict(await asyncio.shield(inflight))
        loop = asyncio.get_running_loop()
        owner_future: asyncio.Future = loop.create_future()
        cache_generation = MCPHandler._memory_cache_generation
        MCPHandler._add_inflight(
            MCPHandler._retrieve_inflight,
            MCPHandler._retrieve_inflight_ts,
            cache_key,
            owner_future,
        )
        gate_entered = False
        try:
            # Cache hits and same-key coalesced callers return above; every
            # distinct live retrieval must still respect the shared read cap.
            # This bounds local embedding, LanceDB, and reranker work without
            # changing result ordering, candidate counts, or request sizing.
            await self._enter_read_gate()
            gate_entered = True
            if force_exact:
                try:
                    result = await self._memory_retrieve_exact(
                        query=query,
                        top_k=top_k,
                    )
                except MemoryBackendUnavailable as exc:
                    details = {
                        "retrieval_status": "degraded",
                        "shared_memory_status": "unavailable",
                        "shared_memory_error": str(exc),
                        "results": [],
                        "total": 0,
                    }
                    raise MemoryBackendUnavailable(
                        str(exc), details=details
                    ) from exc
            else:
                try:
                    fastpath = await self._memory_retrieve_fastpath(
                        query=query,
                        top_k=top_k,
                        force_exact=False,
                    )
                except MemoryBackendUnavailable as exc:
                    try:
                        retriever = self._get_retriever()
                        entries = await retriever.retrieve(
                            query=query,
                            enable_reflection=False,
                            enable_planning=False,
                            top_k=top_k,
                        )
                    except Exception as local_exc:
                        logging.getLogger(__name__).warning(
                            "local_partial_retrieval_unavailable: %s",
                            type(local_exc).__name__,
                        )
                        details = {
                            "retrieval_status": "degraded",
                            "shared_memory_status": "unavailable",
                            "shared_memory_error": str(exc),
                            "local_memory_status": "unavailable",
                            "results": [],
                            "total": 0,
                        }
                        raise MemoryBackendUnavailable(
                            str(exc), details=details
                        ) from local_exc
                    partial = self._merge_retrieval_results(
                        query=query,
                        local_entries=entries[:top_k],
                        fastpath=None,
                        top_k=top_k,
                    )
                    details = {
                        **partial,
                        "retrieval_status": (
                            "partial" if partial["results"] else "degraded"
                        ),
                        "shared_memory_status": "unavailable",
                        "shared_memory_error": str(exc),
                        "local_memory_status": "ready" if partial["results"] else "empty",
                    }
                    if partial["results"]:
                        details["partial_source"] = "simplemem_local"
                    raise MemoryBackendUnavailable(
                        str(exc), details=details
                    ) from exc
                # 8001 is a useful shared fast path, but it can lag a newly
                # committed local durable record.  Never let nonempty backend
                # results hide the local Lance search that owns this MCP write.
                retriever = self._get_retriever()
                entries = await retriever.retrieve(
                    query=query,
                    enable_reflection=False,
                    enable_planning=False,
                    top_k=top_k,
                )
                result = self._merge_retrieval_results(
                    query=query,
                    local_entries=entries[:top_k],
                    fastpath=fastpath,
                    top_k=top_k,
                )
            if int(result.get("total", 0) or 0) <= 0:
                if cache_generation == MCPHandler._memory_cache_generation:
                    self._retrieve_negative_cache_put(
                        key=cache_key,
                        payload=result,
                        max_entries=negative_cache_limit,
                    )
            if cache_generation == MCPHandler._memory_cache_generation:
                self._retrieve_cache_put(
                    key=cache_key,
                    payload=result,
                    max_entries=retrieve_cache_limit,
                )
            owner_future.set_result(dict(result))
            return result
        except asyncio.CancelledError:
            # Coalesced callers await the owner future rather than the owner
            # task.  Settle it on disconnect/cancellation so they cannot wait
            # forever after the owner exits.
            owner_future.cancel()
            raise
        except Exception as exc:
            owner_future.set_exception(exc)
            # The owner raises directly; coalesced waiters still await this error.
            owner_future.exception()
            raise
        finally:
            current = MCPHandler._retrieve_inflight.get(cache_key)
            if current is owner_future:
                MCPHandler._remove_inflight(
                    MCPHandler._retrieve_inflight,
                    MCPHandler._retrieve_inflight_ts,
                    cache_key,
                    owner_future,
                )
            if gate_entered:
                await self._exit_read_gate()

    def _entry_id_arg(self, args: dict) -> str:
        return str(args.get("entry_id") or args.get("memory_id") or "").strip()

    async def _tool_memory_delete(self, args: dict) -> dict:
        entry_id = self._entry_id_arg(args)
        if not entry_id:
            return {"deleted": False, "found": False, "error": "entry_id_required"}
        expected_content_sha256 = str(
            args.get("expected_content_sha256", "") or ""
        ).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected_content_sha256):
            return {
                "deleted": False,
                "found": False,
                "entry_id": entry_id,
                "verified": False,
                "error": "expected_content_sha256_required",
            }
        route_backend = self._uses_memory_backend_id(entry_id)
        if not route_backend and self._memory_backend_base_url():
            route_backend = (
                await self.vector_store.get_entry(self.user.table_name, entry_id)
            ) is None
        if route_backend:
            try:
                result = await self._memory_mutation_backend_call(
                    action="delete",
                    entry_id=entry_id,
                    payload={
                        "reason": str(args.get("reason", "mcp_memory_delete") or ""),
                        "expected_content_sha256": expected_content_sha256,
                    },
                )
            except Exception as exc:
                return {
                    "deleted": False,
                    "found": False,
                    "entry_id": entry_id,
                    "error": f"memory_backend_delete_failed:{exc}",
                }
        else:
            result = await self.vector_store.delete_entry(
                self.user.table_name,
                entry_id,
                expected_content_sha256=expected_content_sha256,
            )
        if route_backend and result.get("deleted"):
            proof_matches = (
                result.get("verified") is True
                and result.get("atomic") is True
                and result.get("absence_verified") is True
                and str(result.get("entry_id", "")) == entry_id
                and str(result.get("content_sha256", "")).lower()
                == expected_content_sha256
            )
            if not proof_matches:
                return {
                    "deleted": False,
                    "found": True,
                    "entry_id": entry_id,
                    "verified": False,
                    "error": "memory_backend_delete_unverified",
                }
        if route_backend and result.get("queued"):
            return {
                "deleted": False,
                "found": True,
                "entry_id": entry_id,
                "verified": False,
                "error": "memory_backend_delete_unverified",
            }
        if result.get("deleted"):
            MCPHandler._invalidate_memory_caches()
        return result

    async def _tool_memory_cleanup_expired(self, args: dict) -> dict:
        """Provide an on-demand, bounded receipt for expired review evidence."""
        configured_limit = max(
            1,
            int(
                getattr(
                    self.settings,
                    "memory_temporary_evidence_purge_batch_size",
                    32,
                )
            ),
        )
        try:
            requested_limit = int(args.get("limit", configured_limit))
        except (TypeError, ValueError):
            raise ValueError("memory_cleanup_expired limit must be an integer")
        limit = max(1, min(configured_limit, requested_limit))
        receipt = await self.vector_store.purge_expired_temporary_review_entries(
            self.user.table_name,
            limit=limit,
        )
        if receipt.get("deleted"):
            MCPHandler._invalidate_memory_caches()
        return {
            "status": "complete",
            "scope": "expired_temporary_review_evidence_only",
            "limit": limit,
            **receipt,
        }

    async def _tool_memory_update(self, args: dict) -> dict:
        entry_id = self._entry_id_arg(args)
        if not entry_id:
            return {"updated": False, "found": False, "error": "entry_id_required"}

        updates: dict[str, Any] = {}
        content = str(args.get("content", args.get("text", ""))).strip()
        if len(content) > int(self.settings.memory_write_max_content_chars):
            raise ValueError(
                f"memory_update content exceeds {self.settings.memory_write_max_content_chars} characters"
            )
        if content:
            updates["lossless_restatement"] = content
        for key in ("timestamp", "location", "topic"):
            if key in args:
                updates[key] = str(args.get(key, "") or "").strip()
        for key in ("keywords", "persons", "entities"):
            if key in args:
                updates[key] = self._string_list_arg(args.get(key))
        if not updates:
            return {"updated": False, "found": False, "error": "updates_required"}

        route_backend = self._uses_memory_backend_id(entry_id)
        if not route_backend and self._memory_backend_base_url():
            route_backend = (
                await self.vector_store.get_entry(self.user.table_name, entry_id)
            ) is None
        if route_backend:
            try:
                result = await self._memory_mutation_backend_call(
                    action="update",
                    entry_id=entry_id,
                    payload={
                        "content": content,
                        "metadata": {
                            k: v
                            for k, v in updates.items()
                            if k != "lossless_restatement"
                        },
                    },
                )
            except Exception as exc:
                return {
                    "updated": False,
                    "found": False,
                    "entry_id": entry_id,
                    "error": f"memory_backend_update_failed:{exc}",
                }
            if result.get("updated") or result.get("queued"):
                MCPHandler._invalidate_memory_caches()
            return result

        embedding = None
        if content:
            llm_client = self.client_manager.get_client(self.api_key)
            embedding = await llm_client.create_bounded_semantic_embedding(content)
        result = await self.vector_store.update_entry(
            self.user.table_name,
            entry_id,
            updates,
            embedding=embedding,
        )
        if result.get("updated"):
            MCPHandler._invalidate_memory_caches()
        return result

    async def _tool_memory_stats(self, args: dict) -> dict:
        stats = self.vector_store.get_stats(self.user.table_name)
        store = MCPHandler._durable_store
        durable = (
            store.queue_counts(user_id=self.user.user_id) if store is not None else {}
        )
        pending = int(durable.get("pending", 0))
        processing = int(durable.get("processing", 0))
        done = int(durable.get("done", 0))
        failed_retryable = int(durable.get("failed_retryable", 0))
        failed_terminal = int(durable.get("failed_terminal", 0))
        quarantined = int(durable.get("quarantined", 0))
        oldest_pending_age_s = durable.get("oldest_pending_age_s")
        user_stats = MCPHandler._write_stats_by_user.get(self.user.user_id, {})
        retry_rate_window = user_stats.get("retryable_failures", 0) / max(
            1, user_stats.get("accepted", 0)
        )
        write_queue = {
            **durable,
            "workers": len(MCPHandler._worker_tasks),
            "accepted_total": user_stats.get("accepted", 0),
            "completed_total": user_stats.get("completed", 0),
            "failed_total": user_stats.get("failed", 0),
            "retryable_failures_total": user_stats.get("retryable_failures", 0),
            "rejected_admission_total": user_stats.get("rejected_admission", 0),
        }
        return {
            "user_id": self.user.user_id,
            "entry_count": stats.get("entry_count", 0),
            "durable_queue": {
                "pending": pending,
                "processing": processing,
                "done": done,
                "failed_retryable": failed_retryable,
                "failed_terminal": failed_terminal,
                "quarantined": quarantined,
                "oldest_pending_age_s": oldest_pending_age_s,
                "retry_rate_window": retry_rate_window,
                "queue_admission_rejects": user_stats.get("rejected_admission", 0),
            },
            "durable_workers_running": len(MCPHandler._worker_tasks),
            "admission_rejects_read": user_stats.get("read_rejects", 0),
            "admission_rejects_write": user_stats.get("rejected_admission", 0),
            "write_queue": write_queue,
        }

    async def _handle_resources_list(self, params: dict) -> dict:
        return {
            "resources": [
                {
                    "uri": f"memory://{self.user.user_id}/stats",
                    "name": "Memory Statistics",
                    "description": "Statistics about your memory store",
                    "mimeType": "application/json",
                },
                {
                    "uri": f"memory://{self.user.user_id}/all",
                    "name": "All Memories",
                    "description": "All stored memory entries",
                    "mimeType": "application/json",
                },
            ]
        }

    async def _handle_resources_read(self, params: dict) -> dict:
        uri = params.get("uri", "")
        if uri.endswith("/stats"):
            content = json.dumps(
                self.vector_store.get_stats(self.user.table_name), ensure_ascii=False
            )
        elif uri.endswith("/all"):
            entries = await self.vector_store.get_all_entries(self.user.table_name)
            content = json.dumps(
                {"entries": [e.to_dict() for e in entries], "total": len(entries)},
                ensure_ascii=False,
            )
        else:
            raise ValueError(f"Unknown resource: {uri}")
        return {
            "contents": [{"uri": uri, "mimeType": "application/json", "text": content}]
        }
