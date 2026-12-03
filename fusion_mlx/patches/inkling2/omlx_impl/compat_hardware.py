# SPDX-License-Identifier: Apache-2.0
"""Compat shim: GPU core count via system_profiler, ported from oMLX."""

import logging
import re
import subprocess

logger = logging.getLogger(__name__)

_SYSTEM_PROFILER = "/usr/sbin/system_profiler"


def get_gpu_core_count():
    try:
        result = subprocess.run(
            [_SYSTEM_PROFILER, "SPDisplaysDataType"],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in result.stdout.splitlines():
            if "Total Number of Cores" in line:
                match = re.search(r"(\d+)", line)
                if match:
                    return int(match.group(1))
    except Exception as exc:
        logger.warning("Could not query GPU core count: %s", exc)
    return None


import mlx.core as mx

_GPU_GENERATION = None


def get_apple_gpu_generation() -> int:
    """Apple GPU family generation from MLX architecture string (g13s->13...)."""
    global _GPU_GENERATION
    if _GPU_GENERATION is None:
        gen = 0
        try:
            arch = str(mx.device_info().get("architecture", ""))
            match = re.search(r"applegpu_g(\d+)", arch.lower())
            if match:
                gen = int(match.group(1))
        except Exception:
            pass
        _GPU_GENERATION = gen
    return _GPU_GENERATION
