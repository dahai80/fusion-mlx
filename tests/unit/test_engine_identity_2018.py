# Issue #2018: loaded-engine descriptor — exists only for resident engines,
# carries resolved path, snapshot revision, and an opaque load generation.
from unittest.mock import MagicMock

from fusion_mlx.pool.engine_pool import EnginePool


def _pool() -> EnginePool:
    return EnginePool()


def _register_loaded(pool: EnginePool, model_id: str, model_path: str) -> None:
    pool._register_entry(
        model_id,
        model_path,
        "llm",
        "batched",
        engine=MagicMock(),
        estimated_size=1024,
    )


def test_registered_unloaded_has_no_descriptor(tmp_path):
    pool = _pool()
    pool._register_entry(
        "ghost", str(tmp_path / "ghost"), "llm", "batched", engine=None
    )
    assert pool.get_loaded_engine_descriptors() == []


def test_descriptor_present_for_resident_engine(tmp_path):
    pool = _pool()
    model_dir = tmp_path / "llama-3b"
    model_dir.mkdir()
    _register_loaded(pool, "llama-3b", str(model_dir))
    descriptors = pool.get_loaded_engine_descriptors()
    assert len(descriptors) == 1
    desc = descriptors[0]
    assert desc["model_id"] == "llama-3b"
    assert desc["resolved_model_path"] == str(model_dir)
    assert desc["engine_generation"] >= 1
    assert desc["loaded_at"] > 0


def test_descriptor_resolves_symlinked_model_path(tmp_path):
    pool = _pool()
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)
    _register_loaded(pool, "llama-3b", str(link_dir))
    desc = pool.get_loaded_engine_descriptors()[0]
    assert desc["resolved_model_path"] == str(real_dir)


def test_snapshot_revision_extracted_from_hf_cache_layout(tmp_path):
    pool = _pool()
    snap = tmp_path / "models--org--name" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    _register_loaded(pool, "org/name", str(snap))
    desc = pool.get_loaded_engine_descriptors()[0]
    assert desc["snapshot_revision"] == "abc123"


def test_snapshot_revision_none_for_plain_dir(tmp_path):
    pool = _pool()
    model_dir = tmp_path / "plain"
    model_dir.mkdir()
    _register_loaded(pool, "plain", str(model_dir))
    desc = pool.get_loaded_engine_descriptors()[0]
    assert desc["snapshot_revision"] is None


def test_generation_bumps_on_each_reload(tmp_path):
    pool = _pool()
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    _register_loaded(pool, "m", str(model_dir))
    first = pool.get_loaded_engine_descriptors()[0]["engine_generation"]
    _register_loaded(pool, "m", str(model_dir))
    second = pool.get_loaded_engine_descriptors()[0]["engine_generation"]
    assert second == first + 1


def test_alias_entries_not_listed_twice(tmp_path):
    pool = _pool()
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    _register_loaded(pool, "base", str(model_dir))
    pool._register_entry(
        "alias", str(model_dir), "llm", "batched", engine=MagicMock(), alias_of="base"
    )
    ids = [d["model_id"] for d in pool.get_loaded_engine_descriptors()]
    assert ids == ["base"]


def test_same_id_other_path_descriptor_distinguishes(tmp_path):
    pool = _pool()
    dir_a = tmp_path / "a"
    dir_a.mkdir()
    dir_b = tmp_path / "b"
    dir_b.mkdir()
    _register_loaded(pool, "m", str(dir_a))
    first = pool.get_loaded_engine_descriptors()[0]
    _register_loaded(pool, "m", str(dir_b))
    second = pool.get_loaded_engine_descriptors()[0]
    assert first["resolved_model_path"] == str(dir_a)
    assert second["resolved_model_path"] == str(dir_b)
    assert second["engine_generation"] > first["engine_generation"]


def test_descriptor_cleared_after_unload(tmp_path):
    pool = _pool()
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    _register_loaded(pool, "m", str(model_dir))
    entry = pool.get_entry("m")
    entry.engine = None
    assert pool.get_loaded_engine_descriptors() == []
