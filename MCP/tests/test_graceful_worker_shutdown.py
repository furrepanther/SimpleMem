from __future__ import annotations

import asyncio
from pathlib import Path

from server.mcp_handler import MCPHandler


def test_shutdown_waits_for_workers_to_finish_accepted_work() -> None:
    """Shutdown signals workers and waits for their accepted work to finish."""

    async def scenario() -> None:
        originals = {
            "_runtime_lock": MCPHandler._runtime_lock,
            "_worker_shutdown": MCPHandler._worker_shutdown,
            "_worker_tasks": MCPHandler._worker_tasks,
            "_retention_task": MCPHandler._retention_task,
            "_shared_fastpath_client": MCPHandler._shared_fastpath_client,
            "_durable_runtime_ready": MCPHandler._durable_runtime_ready,
            "_service_lock_guard": MCPHandler._service_lock_guard,
            "_runtime_event_loop": MCPHandler._runtime_event_loop,
            "_runtime_drained": MCPHandler._runtime_drained,
        }
        shutdown = asyncio.Event()
        worker_observed_shutdown = asyncio.Event()
        release_workers = asyncio.Event()
        completed: list[bool] = []

        async def worker() -> None:
            await shutdown.wait()
            worker_observed_shutdown.set()
            await release_workers.wait()
            completed.append(True)

        tasks = [asyncio.create_task(worker()) for _ in range(12)]
        stop_task: asyncio.Task | None = None
        try:
            MCPHandler._runtime_lock = asyncio.Lock()
            MCPHandler._worker_shutdown = shutdown
            MCPHandler._worker_tasks = tasks
            MCPHandler._retention_task = None
            MCPHandler._shared_fastpath_client = None
            MCPHandler._durable_runtime_ready = True
            MCPHandler._service_lock_guard = None
            MCPHandler._runtime_event_loop = asyncio.get_running_loop()
            MCPHandler._runtime_drained = asyncio.Event()
            MCPHandler._runtime_drained.set()
            MCPHandler._active_runtime_requests = 0

            stop_task = asyncio.create_task(MCPHandler.stop_background_workers())
            await worker_observed_shutdown.wait()

            assert not stop_task.done()
            assert all(not task.cancelled() for task in tasks)
            assert completed == []

            release_workers.set()
            await stop_task

            assert MCPHandler._worker_tasks == []
            assert len(completed) == len(tasks)
            assert all(task.done() and not task.cancelled() for task in tasks)
        finally:
            release_workers.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            if stop_task is not None and not stop_task.done():
                await stop_task
            for name, value in originals.items():
                setattr(MCPHandler, name, value)

    asyncio.run(scenario())


def test_lifespan_delegates_worker_shutdown_to_the_grouped_cleanup() -> None:
    source = (Path(__file__).resolve().parents[1] / "server" / "http_server.py").read_text(
        encoding="utf-8"
    )
    start = source.index("cleanup_task.cancel()")
    end = source.index('print("SimpleMem MCP Server stopped")', start)
    shutdown = source[start:end]

    assert "await MCPHandler.stop_background_workers()" in shutdown
    assert "await asyncio.wait_for(asyncio.shield(task), timeout=5.0)" not in shutdown
