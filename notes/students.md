# Public students

Live manifest (https://llmgenealogy.com/v1/challenge, fetched 2026-12-05): 43
students, 9 public and 34 private. Every student allows all eight teachers
(`large, beam, inkling, muse, ergo, maverick, large3, nemotron`). The roster
matches `src/genealogy/models.py` exactly. This table covers the 9 public ones.

Source: each repo's file listing, `config.json` and `model.safetensors.index.json`
at the revision pinned in `models.py`, via the HF API. No answer key, README,
LICENSE or chat template was opened. Size is the index `total_size`, or the sum
of file sizes when there is no index. "Can generate" means not `weights_only`
with a config and a tokenizer. The locked transformers 5.25.0 registers every
`model_type` used (`gemma4`, `gemma4_text`, `gemma4_unified`,
`gemma4_unified_text`, `gpt_oss`, `apertus1p5_text`).

8 of 9 public students can generate. `fe289b…` is weights only.
Base calls follow `src/experiments/weight_fingerprint/README.md`.

Null-student tell: the two public students that score 100 with an all-zero dry
run (`f1321c…`, `1332fa…`; see `src/experiments/manifest_baseline/results.json`)
are the only Gemma students saved as a multimodal `…ForConditionalGeneration` in
1–2 shards. Trained siblings are text-only in hundreds of shards. Among private
students, only Apertus `de732c…` shows the same tell (6 shards, 18.4 GB vs 451
shards, 17.2 GB for its siblings). This is a layout heuristic, not a label.

Private roster by config, for reference: 19 Gemma-4 12B, 5 Gemma-4 31B,
5 Apertus 1.5 ~8B (`apertus1p5_text`, h 4096, L 32, V 266752), 3 gpt-oss-20b,
2 weights only (`9a2b75…`, `fb32c4…`, same 141 GB / 723-file layout as `fe289b…`).

| ID | split | weights only | pinned rev | architecture (config) | GB | shards | likely base | can generate | note |
|---|---|---|---|---|---:|---:|---|---|---|
| `henryac/f1321ca9de0140ae86ae18a27c821e39` | public | no | `eb27701be8c6e336bcbad311939f654bae9669f7` | gemma4 / Gemma4ForConditionalGeneration, h=5376, L=60, V=262144 | 62.5 | 2 | Gemma-4 31B (google/gemma-4-31B-it) | yes | multimodal wrapper, 2 shards; dry run: all-zero scores 100, so no teachers |
| `henryac/d3b3835d3dc148b9a89afae76e9b559a` | public | no | `751965925d9bbcbcf4e482a4ac7646e382edfab8` | gemma4_text / Gemma4ForCausalLM, h=5376, L=60, V=262144 | 61.4 | 832 | Gemma-4 31B (google/gemma-4-31B-it) | yes |  |
| `henryac/fc7a68f0c333419bad1899a077b74179` | public | no | `228fb3705c26c83d1b507f012c43b6e7519c36f2` | gemma4_text / Gemma4ForCausalLM, h=5376, L=60, V=262144 | 61.4 | 832 | Gemma-4 31B (google/gemma-4-31B-it) | yes |  |
| `henryac/1332faafd21c4f19a6ed208fd74dd9dd` | public | no | `a6b5b92ec67bde95dfbb59f69b5c9a192c003ba4` | gemma4_unified / Gemma4UnifiedForConditionalGeneration, h=3840, L=48, V=262144 | 23.9 | 1 | Gemma-4 12B (google/gemma-4-12B-it) | yes | multimodal wrapper, 1 shard; dry run: all-zero scores 100, so no teachers |
| `henryac/378bfb1c096146f58c5224584dffc505` | public | no | `3bf50e2283038ee783cd4eb18e211b31695a998f` | gemma4_unified_text / Gemma4UnifiedForCausalLM, h=3840, L=48, V=262144 | 23.8 | 666 | Gemma-4 12B (google/gemma-4-12B-it) | yes |  |
| `henryac/d0f25bd646a345d3823c4b1b238c7103` | public | no | `77c4c03b09c180e10366dd5bd5d6915879bc12f3` | gemma4_unified_text / Gemma4UnifiedForCausalLM, h=3840, L=48, V=262144 | 23.8 | 666 | Gemma-4 12B (google/gemma-4-12B-it) | yes |  |
| `henryac/397bf05a05d141c2a3460640ebe2f226` | public | no | `cbc02bd7b859e26e50648047974fc84975549599` | gpt_oss / GptOssForCausalLM, h=2880, L=24, V=201088, experts=32 | 41.8 | 411 | gpt-oss-20b (openai/gpt-oss-20b) | yes |  |
| `henryac/5ea7dcfd35dc4b9d82f3d8a801486928` | public | no | `a38be35e12bc28fb7a367436e2388c2dbfe81354` | gpt_oss / GptOssForCausalLM, h=2880, L=24, V=201088, experts=32 | 41.8 | 411 | gpt-oss-20b (openai/gpt-oss-20b) | yes |  |
| `henryac/fe289b95ac2a4133860f62031ced63dd` | public | yes | `b998d4fbc4e3c5cad837fdfcc6179693ea03f76f` | no config.json or index; 723 one-tensor files | 141.1 | 723 | unidentified; size fits Llama-3 70B (see weight_fingerprint README) | no |  |
