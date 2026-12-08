# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations


def has_symbol(name: str) -> bool:
    return False


def nvfp4_gather_qmm_rhs(*args, **kwargs):
    raise RuntimeError("nvfp4_gather_qmm_rhs native kernel is unavailable")


def sorted_gather_qmm_rows(*args, **kwargs):
    return None
