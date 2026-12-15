# SPDX-License-Identifier: Apache-2.0
import asyncio

from fusion_mlx.adapter.pool import AdapterPool


def test_lru_and_memory_budget(tmp_path, monkeypatch):
    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.load", lambda path: {})
    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.eval", lambda *values: None)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "adapter_config.json").write_text("{}")
    pool = AdapterPool(max_resident_adapters=1, memory_budget_mb=1)

    async def run():
        await pool.get_adapter("base", str(tmp_path / "a"))
        await pool.get_adapter("base", str(tmp_path / "b"))
        assert pool.resident_count == 1
        assert pool.get("base", str(tmp_path / "a")) is None
        assert pool.get("base", str(tmp_path / "b")) is not None

    asyncio.run(run())


def test_prefetch_nonblocking_and_shared_result(tmp_path, monkeypatch):
    (tmp_path / "adapter_config.json").write_text("{}")

    started = None
    loop_holder = {}

    def load(path):
        loop_holder["loop"].call_soon_threadsafe(started.set)
        import time

        time.sleep(0.04)
        return {}

    async def run():
        nonlocal started
        started = asyncio.Event()
        loop_holder["loop"] = asyncio.get_running_loop()
        pool = AdapterPool()
        task = pool.prefetch("base", str(tmp_path))
        assert not task.done()
        await started.wait()
        assert pool.get("base", str(tmp_path)) is None
        await task
        first = pool.get("base", str(tmp_path))
        assert first is not None
        assert await pool.get_adapter("base", str(tmp_path)) is first
        await pool.close()

    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.load", load)
    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.eval", lambda *values: None)
    asyncio.run(run())


def test_no_base_model_loaded_by_adapter_pool(tmp_path, monkeypatch):
    (tmp_path / "adapter_config.json").write_text("{}")
    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.load", lambda path: {})
    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.eval", lambda *values: None)

    async def run():
        pool = AdapterPool()
        await pool.get_adapter("base", str(tmp_path))
        assert pool.resident_count == 1
        assert pool.memory_usage_mb == 0.0

    asyncio.run(run())
