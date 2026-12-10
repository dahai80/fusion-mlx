# Eval data

`ppl_wikitext2_valid_prefix.txt` — first 300,634 characters of the
wikitext-2-raw-v1 **validation** split (Salesforce/wikitext), vendored so
perplexity evaluation is offline-reproducible and identical across
quantization variants. License: CC BY-SA 3.0 (dataset attribution:
Merity et al., "Pointer Sentinel Mixture Models", 2016). The prefix is
trimmed at a line boundary; content is unmodified.

Default window for PPL evaluation: 2048 tokens, non-overlapping.
