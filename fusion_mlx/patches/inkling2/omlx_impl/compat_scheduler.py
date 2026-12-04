# SPDX-License-Identifier: Apache-2.0
"""Compat shim: oMLX scheduler hook is a no-op in fusion."""


def _sync_and_clear_cache(*args, **kwargs):
    return None
