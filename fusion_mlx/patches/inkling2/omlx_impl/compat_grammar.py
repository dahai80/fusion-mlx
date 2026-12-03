# SPDX-License-Identifier: Apache-2.0
"""Compat shim: oMLX api.grammar hook is a no-op in fusion."""


def mark_grammar_thinking_phase(*args, **kwargs):
    return None
