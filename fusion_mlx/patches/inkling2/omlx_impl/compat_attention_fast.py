# SPDX-License-Identifier: Apache-2.0
"""Compat shim: native attention fast extension is unavailable in fusion."""


def has_symbol(name):
    return False
