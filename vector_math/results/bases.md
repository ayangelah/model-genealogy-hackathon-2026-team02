# Student base architectures (config.json only)

All 43 students in `src/genealogy/models.py`. Architecture is read from each student's `config.json` in the Hugging Face caches on the node; nothing was downloaded, no weights were opened, no GPU was used.

Reference shape: `google/gemma-4-31B-it` config in the team cache: `Gemma4ForConditionalGeneration` (`gemma4`), 60 layers, hidden size 5376. A student is flagged unless its model type is `gemma4`/`gemma4_text` with exactly that layer count and hidden size.

For nested (multimodal) configs, layer count and hidden size are taken from `text_config`.

## Summary

- 21 × not 31B shaped: gemma4_unified_text (48 layers, 3840 hidden)
- 8 × Gemma 4 31B shaped (60 layers, 5376 hidden)
- 5 × not 31B shaped: gpt_oss (24 layers, 2880 hidden)
- 5 × not 31B shaped: apertus1p5_text (32 layers, 4096 hidden)
- 3 × no config
- 1 × not 31B shaped: gemma4_unified (48 layers, 3840 hidden)

## Per student

| # | Student ID | Split | Architecture (`model_type`) | Layers | Hidden size | Flag | Config source |
|---|---|---|---|---|---|---|---|
| 1 | `henryac/f1321ca9de0140ae86ae18a27c821e39` | public | Gemma4ForConditionalGeneration (`gemma4`) | 60 | 5376 |  | team cache, pinned revision |
| 2 | `henryac/fc7a68f0c333419bad1899a077b74179` | public | Gemma4ForCausalLM (`gemma4_text`) | 60 | 5376 | text-only config (no vision tower) | team cache, pinned revision |
| 3 | `henryac/d3b3835d3dc148b9a89afae76e9b559a` | public | Gemma4ForCausalLM (`gemma4_text`) | 60 | 5376 | text-only config (no vision tower) | team cache, pinned revision |
| 4 | `henryac/1332faafd21c4f19a6ed208fd74dd9dd` | public | Gemma4UnifiedForConditionalGeneration (`gemma4_unified`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | team cache, pinned revision |
| 5 | `henryac/d0f25bd646a345d3823c4b1b238c7103` | public | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | team cache, pinned revision |
| 6 | `henryac/378bfb1c096146f58c5224584dffc505` | public | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | team cache, pinned revision |
| 7 | `henryac/5ea7dcfd35dc4b9d82f3d8a801486928` | public | GptOssForCausalLM (`gpt_oss`) | 24 | 2880 | **NOT Gemma 4 31B shaped** | team cache, pinned revision |
| 8 | `henryac/397bf05a05d141c2a3460640ebe2f226` | public | GptOssForCausalLM (`gpt_oss`) | 24 | 2880 | **NOT Gemma 4 31B shaped** | team cache, pinned revision |
| 9 | `henryac/fe289b95ac2a4133860f62031ced63dd` | public | unknown | – | – | **NO CONFIG** (weights-only repo, no config.json in the snapshot) | – |
| 10 | `henryac/fcc75b6a7add4ce382ed35ae1467726b` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 11 | `henryac/de732cc1b66d4e2388c9749966b3ca4f` | private | Apertus1p5TextForCausalLM (`apertus1p5_text`) | 32 | 4096 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 12 | `henryac/9bce30de9e4545eb98eab066ff815a1e` | private | Apertus1p5TextForCausalLM (`apertus1p5_text`) | 32 | 4096 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 13 | `henryac/7bfc4833f84e4fb8addb63953ddf5da2` | private | Apertus1p5TextForCausalLM (`apertus1p5_text`) | 32 | 4096 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 14 | `henryac/62760775f5be47ff9b7260a2b416f64f` | private | Apertus1p5TextForCausalLM (`apertus1p5_text`) | 32 | 4096 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 15 | `henryac/f4d6b90b15c848ebab809073cc85eb4b` | private | Apertus1p5TextForCausalLM (`apertus1p5_text`) | 32 | 4096 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 16 | `henryac/13b7febb4f864556abf06fe96be0337b` | private | Gemma4ForCausalLM (`gemma4_text`) | 60 | 5376 | text-only config (no vision tower) | node read-only cache, pinned revision |
| 17 | `henryac/7713b7e2e6234a7d82ce15a9bfdc0ebe` | private | Gemma4ForCausalLM (`gemma4_text`) | 60 | 5376 | text-only config (no vision tower) | node read-only cache, pinned revision |
| 18 | `henryac/bf24beec054b450aace4c84258ff9c56` | private | Gemma4ForCausalLM (`gemma4_text`) | 60 | 5376 | text-only config (no vision tower) | node read-only cache, pinned revision |
| 19 | `henryac/f1a05bbd24a94c7697cc9724f8d875de` | private | Gemma4ForCausalLM (`gemma4_text`) | 60 | 5376 | text-only config (no vision tower) | node read-only cache, pinned revision |
| 20 | `henryac/379dbc2a7ba14981b65ff07e023add7c` | private | Gemma4ForCausalLM (`gemma4_text`) | 60 | 5376 | text-only config (no vision tower) | node read-only cache, pinned revision |
| 21 | `henryac/7bb2dbb1e1cf4ee3b650eb6e0ea314db` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 22 | `henryac/e1242b3c7c2848a585d7f5947df601e5` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 23 | `henryac/db5bb7dbf9144034aa6372bb71245ca5` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 24 | `henryac/fa705e297d184c4aa4e08a8762085348` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 25 | `henryac/3ebcc2a7150642e59fc8de8fb4899c5a` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 26 | `henryac/5ca812ab51554e51bcfcc55f2cda84fd` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 27 | `henryac/b38a459a64f5404f8181c2aaf07b7ae3` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 28 | `henryac/c65c6abfa7034bc6a3cdd54063182d64` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 29 | `henryac/c6777ca8f4c040c7bf97eff9eca00686` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 30 | `henryac/5ba3ff6b56e74d92b45fc26ecee9eb7d` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 31 | `henryac/c7d39256414045558c88b4d9f58b274b` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 32 | `henryac/536a635ea3a345529e6851fe09a54b20` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 33 | `henryac/81ae97f236224317b40b0e07a82a144c` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 34 | `henryac/9c7723b2e4a341e0b270f06d1644b1f0` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 35 | `henryac/7d6c3686b7204532bfb44a09662816af` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 36 | `henryac/9870ba1ae19141fd9f5307925d661a02` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 37 | `henryac/a39835e0e05b40f2bf01ce66fd574415` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 38 | `henryac/038c3edbd43d4ae884748f31131f0254` | private | Gemma4UnifiedForCausalLM (`gemma4_unified_text`) | 48 | 3840 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 39 | `henryac/9e85d3ecceea4a52a41c4309646a33c6` | private | GptOssForCausalLM (`gpt_oss`) | 24 | 2880 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 40 | `henryac/d137271224964f4cacc575ed82ba82e7` | private | GptOssForCausalLM (`gpt_oss`) | 24 | 2880 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 41 | `henryac/4664657db8f34f91801b8bcd2387c8b6` | private | GptOssForCausalLM (`gpt_oss`) | 24 | 2880 | **NOT Gemma 4 31B shaped** | node read-only cache, pinned revision |
| 42 | `henryac/9a2b75d6dcc04919a639de6852baf72b` | private | unknown | – | – | **NO CONFIG** (weights-only repo, no config.json in the snapshot) | – |
| 43 | `henryac/fb32c4371e56488fae7d798ec19ab2cd` | private | unknown | – | – | **NO CONFIG** (weights-only repo, no config.json in the snapshot) | – |

## Notes

- The three students with no config are the ones marked `weights_only=True` in `models.py`. Their cached snapshots contain only `weights-*.safetensors` shards and a LICENSE (plus an unopened `answer_key.json` in the public one), so their architecture cannot be reported from config.
- The eight public students with a config sit in the node read-only cache at a revision other than the one pinned in `models.py`; the pinned revision is in the team cache (`/home/team02/hf-cache`) and was used. For each of the eight, the config content is identical at both revisions.
- Flags are based on config fields only. A matching config does not prove the weights derive from Gemma 4 31B.

## Exact base per family (weight-slice check)

Relative difference = ‖student − candidate‖ / ‖candidate‖ on a 256-row slice of each tensor (rows 0–255; rows 10000–10255 for the embedding). `0 (exact)` means the slices are identical.

All slices and safetensors headers were reused from `vector_math/tensor_cache/`, left by an earlier run in this folder; this task fetched no weights. It made 9 metadata-only Hub API requests, 4 s apart (file hashes for 7 Apertus candidates, 2 candidate searches). Five tensors per pair were already cached, so all five are reported rather than two or three.

| Family | Student used | Why this student | Identified base | Confidence |
|---|---|---|---|---|
| Gemma 4 Unified, 48 layers / 3840 | `henryac/1332faaf…` (public) | answer key all zero | `google/gemma-4-12B-it` | exact: all 5 slices identical |
| gpt_oss, 24 layers / 2880 | `henryac/5ea7dcfd…` (public) | no public gpt_oss student has an all-zero key (both have the same non-zero key) | `openai/gpt-oss-20b` | nearest on all 5 slices, not identical (student is trained) |
| apertus1p5, 32 layers / 4096 | `henryac/de732cc1…` (private) | family has no public student, so no key; chosen because its repo layout (15 files) differs from the other four (460 files) | `swiss-ai/Apertus-v1.5-8B` | exact against an ungated byte-identical mirror; the gated original itself was not read |

### Gemma 4 Unified (48 layers / 3840)

Student `henryac/1332faafd21c4f19a6ed208fd74dd9dd`:

| Candidate | Layers / hidden | Same name+shape tensors | L0.q_proj | L24.q_proj | L24.down_proj | L47.o_proj | embed_tokens |
|---|---|---|---|---|---|---|---|
| `google/gemma-4-12B-it` | 48 / 3840 | 666/666 | 0 (exact) | 0 (exact) | 0 (exact) | 0 (exact) | 0 (exact) |
| `google/gemma-4-12B` | 48 / 3840 | 666/666 | 2.08e-01 | 3.60e-01 | 5.01e-01 | 1.81e+00 | 2.91e-01 |
| `google/gemma-4-12B-it-qat-q4_0-unquantized` | 48 / 3840 | 666/666 | 1.32e-01 | 1.19e-01 | 1.91e-01 | 1.15e+00 | 1.32e-01 |
| `google/gemma-4-12B-it-assistant` | 4 / 1024 | 7/666 | shape mismatch, not a candidate | | | | |
| `henryac/b46506cd3f3f48faaa5d14ec572472a9` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 1.66e-02 | 1.82e-02 | 3.26e-02 | 7.62e-03 | 1.58e-02 |
| `henryac/cb47cd23195b48d589f598053d4bb7a0` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 1.65e-02 | 1.82e-02 | 3.26e-02 | 7.61e-03 | 1.57e-02 |
| `henryac/9082a3b9c475474aad055bcdd30f6e31` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 1.67e-02 | 1.84e-02 | 3.27e-02 | 7.76e-03 | 1.59e-02 |
| `henryac/1b06007508a440389aaa3b41e122f6f1` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 1.69e-02 | 1.85e-02 | 3.27e-02 | 7.89e-03 | 1.59e-02 |
| `henryac/7a7632abdee84a4a9f417236640b91ab` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 1.57e-02 | 2.32e-02 | 3.97e-02 | 9.52e-03 | 1.90e-02 |
| `henryac/a949578e0fc146b0adca028a20fc92e7` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 1.58e-02 | 2.30e-02 | 3.99e-02 | 9.70e-03 | 1.90e-02 |
| `henryac/ab8c9aed494e4639813f58df199a7987` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 1.56e-02 | 2.31e-02 | 3.96e-02 | 9.50e-03 | 1.90e-02 |
| `henryac/910f15b9d5fa45808b1d21903935b8cf` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 1.55e-02 | 2.32e-02 | 3.96e-02 | 9.66e-03 | 1.91e-02 |

Student `henryac/d0f25bd646a345d3823c4b1b238c7103` (extra check, same cached data):

| Candidate | Layers / hidden | Same name+shape tensors | L0.q_proj | L24.q_proj | L24.down_proj | L47.o_proj | embed_tokens |
|---|---|---|---|---|---|---|---|
| `google/gemma-4-12B-it` | 48 / 3840 | 666/666 | 1.67e-02 | 1.85e-02 | 3.28e-02 | 7.78e-03 | 1.59e-02 |
| `google/gemma-4-12B` | 48 / 3840 | 666/666 | 2.08e-01 | 3.60e-01 | 5.02e-01 | 1.81e+00 | 2.91e-01 |
| `google/gemma-4-12B-it-qat-q4_0-unquantized` | 48 / 3840 | 666/666 | 1.33e-01 | 1.20e-01 | 1.94e-01 | 1.15e+00 | 1.32e-01 |
| `google/gemma-4-12B-it-assistant` | 4 / 1024 | 7/666 | shape mismatch, not a candidate | | | | |
| `henryac/b46506cd3f3f48faaa5d14ec572472a9` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 4.14e-03 | 5.31e-03 | 9.59e-03 | 2.90e-03 | 4.58e-03 |
| `henryac/cb47cd23195b48d589f598053d4bb7a0` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 4.83e-03 | 5.15e-03 | 9.45e-03 | 2.88e-03 | 4.36e-03 |
| `henryac/9082a3b9c475474aad055bcdd30f6e31` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 1.37e-03 | 1.65e-03 | 2.40e-03 | 1.05e-03 | 1.58e-03 |
| `henryac/1b06007508a440389aaa3b41e122f6f1` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 5.22e-03 | 5.88e-03 | 9.47e-03 | 3.12e-03 | 4.63e-03 |
| `henryac/7a7632abdee84a4a9f417236640b91ab` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 2.31e-02 | 2.93e-02 | 4.57e-02 | 9.28e-03 | 2.32e-02 |
| `henryac/a949578e0fc146b0adca028a20fc92e7` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 2.32e-02 | 2.90e-02 | 4.53e-02 | 9.12e-03 | 2.31e-02 |
| `henryac/ab8c9aed494e4639813f58df199a7987` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 2.29e-02 | 2.93e-02 | 4.56e-02 | 9.28e-03 | 2.32e-02 |
| `henryac/910f15b9d5fa45808b1d21903935b8cf` (non-challenge henryac repo) | 48 / 3840 | 666/666 | 2.29e-02 | 2.92e-02 | 4.55e-02 | 9.31e-03 | 2.32e-02 |

- The 8 `henryac/*` rows are repos that are not in `models.py`; they are included only because their slices were already cached. They are not base candidates.

### gpt_oss (24 layers / 2880)

Student `henryac/5ea7dcfd35dc4b9d82f3d8a801486928`:

| Candidate | Layers / hidden | Same name+shape tensors | L0.q_proj | L12.q_proj | L12.router | L23.o_proj | embed_tokens |
|---|---|---|---|---|---|---|---|
| `openai/gpt-oss-20b` | 24 / 2880 | 363/411 | 3.62e-03 | 1.31e-02 | 2.95e-02 | 2.76e-05 | 2.15e-05 |
| `openai/gpt-oss-safeguard-20b` | 24 / 2880 | 363/411 | 3.70e-03 | 1.32e-02 | 3.22e-02 | 1.91e-04 | 1.22e-04 |

Student `henryac/397bf05a05d141c2a3460640ebe2f226` (extra check, same cached data):

| Candidate | Layers / hidden | Same name+shape tensors | L0.q_proj | L12.q_proj | L12.router | L23.o_proj | embed_tokens |
|---|---|---|---|---|---|---|---|
| `openai/gpt-oss-20b` | 24 / 2880 | 363/411 | 3.69e-03 | 1.33e-02 | 3.03e-02 | 2.77e-05 | 2.15e-05 |
| `openai/gpt-oss-safeguard-20b` | 24 / 2880 | 363/411 | 3.77e-03 | 1.34e-02 | 3.28e-02 | 1.91e-04 | 1.22e-04 |

Student `henryac/9e85d3ecceea4a52a41c4309646a33c6` (extra check, same cached data):

| Candidate | Layers / hidden | Same name+shape tensors | L0.q_proj | L12.q_proj | L12.router | L23.o_proj | embed_tokens |
|---|---|---|---|---|---|---|---|
| `openai/gpt-oss-20b` | 24 / 2880 | 363/411 | 1.27e-03 | 4.86e-03 | 1.12e-02 | 7.38e-06 | 3.32e-06 |
| `openai/gpt-oss-safeguard-20b` | 24 / 2880 | 363/411 | 1.48e-03 | 5.15e-03 | 1.68e-02 | 1.89e-04 | 1.20e-04 |

- For scale, `openai/gpt-oss-safeguard-20b` vs `openai/gpt-oss-20b` on the same slices: L0.q_proj 7.66e-04, L12.q_proj 1.71e-03, L12.router 1.27e-02, L23.o_proj 1.89e-04, embed_tokens 1.20e-04. The student sits much closer to `gpt-oss-20b` than the two candidates sit to each other on the last-layer `o_proj` and the embedding; on the other three tensors the student's own training delta is larger than the gap between the candidates, but `gpt-oss-20b` is still the nearer one on every tensor and for all three students checked.
- 48 of the student's 411 tensors (the MoE expert matrices, `experts.gate_up_proj` / `experts.down_proj`) have no same-named partner: both candidates store them as `*_blocks` / `*_scales`, the student stores them as plain BF16. They were not compared.
- Hub search (`author=openai`, `gpt-oss`) returns only `gpt-oss-20b`, `gpt-oss-120b`, `gpt-oss-safeguard-20b`, `gpt-oss-safeguard-120b`. The two 120b repos were ruled out by name only; their headers were not read.

### apertus1p5 (32 layers / 4096)

Student `henryac/de732cc1b66d4e2388c9749966b3ca4f`:

| Candidate | Layers / hidden | Same name+shape tensors | L0.q_proj | L16.q_proj | L16.down_proj | L31.o_proj | embed_tokens |
|---|---|---|---|---|---|---|---|
| `cpral/Apertus-V1.5-8B-ungated` | 32 / 4096 | 451/451 | 0 (exact) | 0 (exact) | 0 (exact) | 0 (exact) | 0 (exact) |
| `swiss-ai/Apertus-v1.5-8B` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `swiss-ai/Apertus-v1.5-8B-base` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `swiss-ai/Apertus-v1.5-8B-SFT` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `swiss-ai/Apertus-v1.5-8B-RL` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `swiss-ai/Apertus-v1.5-8B-DPO` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `andreasmartin/apertus-v1.5-8b-text` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |

Student `henryac/9bce30de9e4545eb98eab066ff815a1e` (extra check, same cached data):

| Candidate | Layers / hidden | Same name+shape tensors | L0.q_proj | L16.q_proj | L16.down_proj | L31.o_proj | embed_tokens |
|---|---|---|---|---|---|---|---|
| `cpral/Apertus-V1.5-8B-ungated` | 32 / 4096 | 451/451 | 2.12e-03 | 2.40e-03 | 2.73e-03 | 2.58e-03 | 8.47e-04 |
| `swiss-ai/Apertus-v1.5-8B` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `swiss-ai/Apertus-v1.5-8B-base` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `swiss-ai/Apertus-v1.5-8B-SFT` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `swiss-ai/Apertus-v1.5-8B-RL` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `swiss-ai/Apertus-v1.5-8B-DPO` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |
| `andreasmartin/apertus-v1.5-8b-text` | not read | not read | not compared: gated, weights not accessible |  |  |  |  |

Which official release the matching mirror is (file metadata only, LFS sha256 of the safetensors shards):

| Repo | Gated | Safetensors files | Total bytes | Shards with sha256 identical to `cpral/Apertus-V1.5-8B-ungated` |
|---|---|---|---|---|
| `cpral/Apertus-V1.5-8B-ungated` | no | 6 | 18396141524 | (reference) |
| `swiss-ai/Apertus-v1.5-8B` | yes | 6 | 18396141524 | 6 / 6 |
| `swiss-ai/Apertus-v1.5-8B-base` | yes | 6 | 18140889196 | 0 / 6 |
| `swiss-ai/Apertus-v1.5-8B-SFT` | yes | 6 | 18396141444 | 2 / 6 |
| `swiss-ai/Apertus-v1.5-8B-RL` | yes | 7 | 18396141428 | 2 / 6 |
| `swiss-ai/Apertus-v1.5-8B-DPO` | yes | 6 | 18396141508 | 2 / 6 |
| `andreasmartin/apertus-v1.5-8b-text` | yes | 1 | 16110004136 | 0 / 6 |

- `cpral/Apertus-V1.5-8B-ungated` is byte-identical to `swiss-ai/Apertus-v1.5-8B` (6 of 6 shards, same file names), so the exact slice match carries over to the official repo.
- `-SFT`, `-RL` and `-DPO` share only 2 shards with it and `-base` none; their weights are gated and an earlier run got HTTP 403 (recorded in `results/slices.json`), so no relative difference could be computed for them or for `andreasmartin/apertus-v1.5-8b-text`. I did not retry.
- The student's own shards are re-split (`weights-0000N.safetensors`), so its file hashes match no candidate; the match rests on the 5 slices.
- Hub search for `Apertus-v1.5-8B` returned 39 repos; the rest are quantised, MLX, GGUF or LoRA derivatives and were not checked.

## Safetensors headers: no-config students and a non-challenge checkpoint

"Non-challenge" is read here as the 8 `henryac/*` repos listed in `scripts/slices.py` that are not in `models.py`. One was asked for; all 8 headers were already cached, so all are listed.

| Repo | Header source | Tensors | Layers | Hidden | Vocab | Layer-0 q_proj / k_proj | Layer-0 MLP down_proj | Tensors with same name+shape as: Gemma 4 31B / Unified / gpt_oss / apertus | Matches |
|---|---|---|---|---|---|---|---|---|---|
| `henryac/9a2b75d6dcc04919a639de6852baf72b` | local read-only cache, pinned revision | 723 | 80 | 8192 | 128256 | [8192, 8192] / [1024, 8192] | [8192, 28672] | 0/723 / 0/723 / 0/723 / 0/723 | **none of the four families** |
| `henryac/fb32c4371e56488fae7d798ec19ab2cd` | local read-only cache, pinned revision | 723 | 80 | 8192 | 128256 | [8192, 8192] / [1024, 8192] | [8192, 28672] | 0/723 / 0/723 / 0/723 / 0/723 | **none of the four families** |
| `henryac/fe289b95ac2a4133860f62031ced63dd` | cached header | 723 | 80 | 8192 | 128256 | [8192, 8192] / [1024, 8192] | [8192, 28672] | 0/723 / 0/723 / 0/723 / 0/723 | **none of the four families** |
| `henryac/b46506cd3f3f48faaa5d14ec572472a9` (non-challenge) | cached header | 666 | 48 | 3840 | 262144 | [4096, 3840] / [2048, 3840] | [3840, 15360] | 144/666 / 666/666 / 0/666 / 0/666 | **Gemma 4 Unified** |
| `henryac/cb47cd23195b48d589f598053d4bb7a0` (non-challenge) | cached header | 666 | 48 | 3840 | 262144 | [4096, 3840] / [2048, 3840] | [3840, 15360] | 144/666 / 666/666 / 0/666 / 0/666 | **Gemma 4 Unified** |
| `henryac/9082a3b9c475474aad055bcdd30f6e31` (non-challenge) | cached header | 666 | 48 | 3840 | 262144 | [4096, 3840] / [2048, 3840] | [3840, 15360] | 144/666 / 666/666 / 0/666 / 0/666 | **Gemma 4 Unified** |
| `henryac/1b06007508a440389aaa3b41e122f6f1` (non-challenge) | cached header | 666 | 48 | 3840 | 262144 | [4096, 3840] / [2048, 3840] | [3840, 15360] | 144/666 / 666/666 / 0/666 / 0/666 | **Gemma 4 Unified** |
| `henryac/7a7632abdee84a4a9f417236640b91ab` (non-challenge) | cached header | 666 | 48 | 3840 | 262144 | [4096, 3840] / [2048, 3840] | [3840, 15360] | 144/666 / 666/666 / 0/666 / 0/666 | **Gemma 4 Unified** |
| `henryac/a949578e0fc146b0adca028a20fc92e7` (non-challenge) | cached header | 666 | 48 | 3840 | 262144 | [4096, 3840] / [2048, 3840] | [3840, 15360] | 144/666 / 666/666 / 0/666 / 0/666 | **Gemma 4 Unified** |
| `henryac/ab8c9aed494e4639813f58df199a7987` (non-challenge) | cached header | 666 | 48 | 3840 | 262144 | [4096, 3840] / [2048, 3840] | [3840, 15360] | 144/666 / 666/666 / 0/666 / 0/666 | **Gemma 4 Unified** |
| `henryac/910f15b9d5fa45808b1d21903935b8cf` (non-challenge) | cached header | 666 | 48 | 3840 | 262144 | [4096, 3840] / [2048, 3840] | [3840, 15360] | 144/666 / 666/666 / 0/666 / 0/666 | **Gemma 4 Unified** |

- All three no-config students have the same header: 723 BF16 tensors, 80 layers, hidden 8192, vocab 128256, MLP width 28672. That matches none of the four config families; it is the Llama 3.x 70B layout. They form a fifth family.
- For the public one (`fe289b95…`), `results/slices.json` from the earlier run already holds slice comparisons against Llama 70B candidates, nearest `meta-llama/Llama-3.1-70B-Instruct` (6e-3 to 9e-3 on mid and late layers). I did not recompute or extend that.
- Every non-challenge checkpoint has exactly the Gemma 4 Unified text layout (666 of 666 tensors, 48 layers, hidden 3840).
