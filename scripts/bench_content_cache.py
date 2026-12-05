# 1862: quantify content-block reuse vs chained prefix hashing on
# agent-like traces. Deterministic CPU simulation — no model load.
#
# Trace model: a fixed system scaffold with a per-turn slot (date/clock),
# an appended tool result of varying content, then a long STABLE tail of
# reference docs. Chained hashes (paged_cache BlockHash) die at the first
# edited chunk; content hashes hit every stable chunk after it.
import argparse
import hashlib
import logging
import struct

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("bench-1862")

CHUNK = 128


def chained_hits(chunks):
    # vLLM-style chained hash: consecutive identical blocks from index 0.
    hits = 0
    for i, c in enumerate(chunks):
        h = hashlib.sha256(struct.pack(f"{len(c)}q", *c)).digest()
        if (
            i == 0
            or h
            != hashlib.sha256(
                struct.pack(f"{len(chunks[i - 1])}q", *chunks[i - 1])
            ).digest()
        ):
            break
        hits += len(c)
    return hits


def content_hits(chunks, seen):
    hits = 0
    for c in chunks:
        key = hashlib.sha256(struct.pack(f"{len(c)}q", *c)).digest()
        if key in seen:
            hits += len(c)
        else:
            seen.add(key)
    return hits


def build_turn(scaffold, turn, edit_at=10):
    # edit_at: scaffold slot (date/clock) position in chunks; tool result
    # follows; tail chunks stable across turns.
    chunks = [
        list(scaffold[i * CHUNK : (i + 1) * CHUNK])
        for i in range(len(scaffold) // CHUNK)
    ]
    chunks[edit_at] = [(t + turn) % 32000 for t in chunks[edit_at]]
    chunks.append([(turn * 7 + j) % 32000 for j in range(CHUNK)])
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--scaffold-chunks", type=int, default=48)
    args = ap.parse_args()

    scaffold = [(i * 31 + 7) % 32000 for i in range(args.scaffold_chunks * CHUNK)]
    chained_total = content_total = prompt_total = 0
    seen = set()
    for turn in range(args.turns):
        chunks = build_turn(scaffold, turn)
        prompt_total += sum(len(c) for c in chunks)
        chained_total += chained_hits(chunks)
        content_total += content_hits(chunks, seen)

    cr = 100.0 * chained_total / prompt_total
    kr = 100.0 * content_total / prompt_total
    logger.info(
        "turns=%d scaffold_chunks=%d chunk=%d", args.turns, args.scaffold_chunks, CHUNK
    )
    logger.info("prompt tokens total: %d", prompt_total)
    logger.info("chained prefix reuse: %d tokens (%.1f%%)", chained_total, cr)
    logger.info("content block reuse:  %d tokens (%.1f%%)", content_total, kr)
    logger.info(
        "extra reuse: %.1fx tokens",
        (content_total - chained_total) / max(1, prompt_total) * 100,
    )
    # remap cost context: 2 rope passes over hit tokens, ~microseconds per
    # 128-token block vs full attention prefill recompute per token.


if __name__ == "__main__":
    main()
