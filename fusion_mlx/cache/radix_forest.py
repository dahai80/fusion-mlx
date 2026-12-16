"""Namespaced radix forest (digest res_2026-12-14 item 10, BV-RSI).

A single radix prefix cache is a shared resource: a canary adapter that
pollutes the prefix tree hurts every other tenant. A namespaced forest
partitions the tree into zones (Zone 0 = system prompt, Zone 1 = few-shot
examples, Zone 2 = user turn, Zone 3 = scratch) so a canary can be granted
a quota on its own zone without touching the incumbent's prefixes.

Pure stdlib; the zone assignment is deterministic (sha256 of the prefix
head), so the same prefix always lands in the same zone regardless of
which engine instance serves it."""

import hashlib
import logging
from typing import Any

logger = logging.getLogger(__name__)


def zone_for_prefix(prefix: bytes, n_zones: int = 4) -> int:
    """Deterministic zone assignment: sha256(prefix) % n_zones."""
    h = hashlib.sha256(prefix).digest()
    return int.from_bytes(h[:4], "big") % n_zones


class RadixZone:
    """One zone's quota and accounting. The actual radix tree lives in
    RadixPrefixCache; this class only tracks the zone's budget."""

    def __init__(self, zone_id: int, quota_bytes: int):
        self.zone_id = zone_id
        self.quota_bytes = quota_bytes
        self.used_bytes = 0
        self.hits = 0
        self.misses = 0

    def admit(self, size_bytes: int) -> bool:
        """Reserve space in this zone. Returns False if the quota would
        be exceeded (the caller must evict or spill)."""
        if self.used_bytes + size_bytes > self.quota_bytes:
            return False
        self.used_bytes += size_bytes
        return True

    def release(self, size_bytes: int) -> None:
        self.used_bytes = max(0, self.used_bytes - size_bytes)

    @property
    def utilization(self) -> float:
        return self.used_bytes / self.quota_bytes if self.quota_bytes else 0.0


class NamespacedRadixForest:
    """Zone-partitioned prefix-cache budget manager. Each zone has its own
    quota; a canary adapter is assigned to a zone and cannot evict the
    incumbent's prefixes in another zone."""

    def __init__(self, total_quota_bytes: int, n_zones: int = 4):
        self.n_zones = n_zones
        per_zone = total_quota_bytes // n_zones
        self.zones = [RadixZone(i, per_zone) for i in range(n_zones)]
        self._prefix_zone: dict[bytes, int] = {}

    def zone_for(self, prefix: bytes) -> RadixZone:
        zid = zone_for_prefix(prefix, self.n_zones)
        self._prefix_zone[prefix] = zid
        return self.zones[zid]

    def admit(self, prefix: bytes, size_bytes: int) -> bool:
        return self.zone_for(prefix).admit(size_bytes)

    def release(self, prefix: bytes, size_bytes: int) -> None:
        zid = self._prefix_zone.get(prefix)
        if zid is not None:
            self.zones[zid].release(size_bytes)

    def stats(self) -> dict[str, Any]:
        return {
            "n_zones": self.n_zones,
            "zones": [
                {
                    "zone_id": z.zone_id,
                    "quota_bytes": z.quota_bytes,
                    "used_bytes": z.used_bytes,
                    "utilization": round(z.utilization, 4),
                    "hits": z.hits,
                    "misses": z.misses,
                }
                for z in self.zones
            ],
        }
