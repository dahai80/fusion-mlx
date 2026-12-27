import json
import os
import sys
import time
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "11555"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
KEY = ""
try:
    sj = json.load(open(os.path.expanduser("~/.fusion-mlx/settings.json")))
    KEY = (sj.get("auth") or {}).get("api_key") or ""
except Exception as exc:
    print(f"settings.json read failed: {exc}")

PROMPTS = [
    "Explain how a heat pump works in winter.",
    "Summarize the plot of Moby Dick in five sentences.",
    "Write a short email requesting a project deadline extension.",
    "What are three healthy breakfast ideas for busy mornings?",
    "Explain the difference between TCP and UDP.",
    "Describe how to make a simple tomato pasta sauce.",
    "Why do leaves change color in autumn?",
    "Give tips for improving sleep quality.",
    "Explain what inflation means to a high school student.",
    "Write a haiku about rain on a tin roof.",
    "How does a bicycle gearbox multiply pedaling force?",
    "List five ways to reduce household energy use.",
    "Explain recursion with a small example.",
    "What causes the common cold and how does the body fight it?",
    "Describe the water cycle in plain language.",
    "Write a two-sentence product review for a desk lamp.",
    "How do solar panels convert sunlight to electricity?",
    "Give a beginner plan for learning guitar.",
    "Explain why ice floats on water.",
    "Summarize the rules of chess in six sentences.",
]

results = []
for i, p in enumerate(PROMPTS[:N]):
    body = json.dumps(
        {
            "model": "qwen3.5-4b-4bit-mtp-real2",
            "messages": [{"role": "user", "content": p}],
            "temperature": 0.7,
            "max_tokens": 160,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.load(resp)
        usage = data.get("usage", {})
        comp = usage.get("completion_tokens", 0)
        dt = time.monotonic() - t0
        results.append((comp, dt, comp / dt if dt > 0 else 0.0))
        print(f"[{i + 1}/{N}] completion={comp} dt={dt:.2f}s tps={comp / dt:.1f}")
    except Exception as exc:
        print(f"[{i + 1}/{N}] FAILED: {exc}")

tot_tok = sum(r[0] for r in results)
tot_t = sum(r[1] for r in results)
print(f"SUMMARY requests={len(results)} tokens={tot_tok} time={tot_t:.1f}s tps={tot_tok / tot_t:.1f}" if results else "SUMMARY no results")
