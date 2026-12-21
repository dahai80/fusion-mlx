# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from pathlib import Path


def _isolated_python(code: str) -> subprocess.CompletedProcess[str]:
    worktree = Path(__file__).resolve().parents[2]
    command = f"import sys; sys.path.insert(0, {str(worktree)!r}); {code}"
    return subprocess.run(
        [sys.executable, "-I", "-c", command],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_cli_import_does_not_load_serving_stack():
    code = (
        "import fusion_mlx.cli; "
        "heavy = ['fusion_mlx.pool', 'fusion_mlx.scheduler', 'fusion_mlx.server', "
        "'fusion_mlx.engine_core', 'mlx_lm', 'transformers', 'torch']; "
        "loaded = [name for name in heavy if name in sys.modules]; "
        "assert not loaded, f'lightweight CLI eagerly loaded: {loaded}'"
    )
    result = _isolated_python(code)
    assert result.returncode == 0, result.stderr


def test_lazy_toplevel_exports_match_submodules():
    code = (
        "import fusion_mlx; "
        "from fusion_mlx.pool import EnginePool; "
        "from fusion_mlx.scheduler import Scheduler; "
        "from fusion_mlx.server import Server; "
        "from fusion_mlx.engine_core import AsyncEngineCore; "
        "assert fusion_mlx.EnginePool is EnginePool; "
        "assert fusion_mlx.Scheduler is Scheduler; "
        "assert fusion_mlx.Server is Server; "
        "assert fusion_mlx.AsyncEngineCore is AsyncEngineCore"
    )
    result = _isolated_python(code)
    assert result.returncode == 0, result.stderr
