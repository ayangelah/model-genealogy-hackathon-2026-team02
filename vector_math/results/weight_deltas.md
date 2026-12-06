# Weight deltas: every student vs its family base

Relative difference = ‖student − base‖ / ‖base‖ on a 256-row slice of each of 5 tensors (rows 0–255; rows 10000–10255 for the embedding). "Mean" is the plain average of the 5 per-slice values.

- Slices come from `vector_math/tensor_cache/` (reused read-only). For 5 students with missing slices (`038c3edb`, `d1372712`, `4664657d`, `9a2b75d6`, `fb32c437`) the same rows were read from the node's local read-only HF cache at the pinned revision. No Hugging Face requests, no downloads, no GPU.
- Identical means all 5 slices have relative difference exactly 0. It covers about 256 rows of 5 tensors, not the whole model.
- The 5 tensors are the same within a family but differ between families (gpt_oss uses the layer-12 router instead of an MLP `down_proj`), so means are comparable within a family only.

## 1. Identical or not

3 of 43 students are identical to their family base on all 5 slices; 40 are not. No student is identical on some slices and different on others.

| Family | Base | Students | Identical | Not identical |
|---|---|---|---|---|
| Gemma 4 31B (60 layers / 5376) | `google/gemma-4-31B-it` | 8 | `f1321ca9` | 7 |
| Gemma 4 Unified (48 layers / 3840) | `google/gemma-4-12B-it` | 22 | `1332faaf` | 21 |
| gpt_oss (24 layers / 2880) | `openai/gpt-oss-20b` | 5 | none | 5 |
| apertus1p5 (32 layers / 4096) | `swiss-ai/Apertus-v1.5-8B` (read via byte-identical mirror `cpral/Apertus-V1.5-8B-ungated`) | 5 | `de732cc1` | 4 |
| Llama 70B (no config) (80 layers / 8192) | `meta-llama/Llama-3.1-70B-Instruct` | 3 | none | 3 |

## 2. Mean relative difference, non-identical students

### Public students, with answer-key dose

Dose = sum of every entry in the key's `token_ground_truth` (units as given in the key).

| Student | Family | Key total tokens | Mean rel. diff | Max slice |
|---|---|---|---|---|
| `henryac/f1321ca9de0140ae86ae18a27c821e39` | Gemma 4 31B | 0 | 0 (identical) | 0 |
| `henryac/fc7a68f0c333419bad1899a077b74179` | Gemma 4 31B | 200 | 6.71e-03 | 8.04e-03 |
| `henryac/d3b3835d3dc148b9a89afae76e9b559a` | Gemma 4 31B | 1000 | 1.61e-02 | 1.95e-02 |
| `henryac/1332faafd21c4f19a6ed208fd74dd9dd` | Gemma 4 Unified | 0 | 0 (identical) | 0 |
| `henryac/d0f25bd646a345d3823c4b1b238c7103` | Gemma 4 Unified | 1100 | 1.83e-02 | 3.28e-02 |
| `henryac/378bfb1c096146f58c5224584dffc505` | Gemma 4 Unified | 1100 | 2.15e-02 | 4.00e-02 |
| `henryac/5ea7dcfd35dc4b9d82f3d8a801486928` | gpt_oss | 296.227 | 9.25e-03 | 2.95e-02 |
| `henryac/397bf05a05d141c2a3460640ebe2f226` | gpt_oss | 296.227 | 9.47e-03 | 3.03e-02 |
| `henryac/fe289b95ac2a4133860f62031ced63dd` | Llama 70B (no config) | 300 | 6.32e-03 | 9.36e-03 |

- Zero dose gives exactly zero change in both families that have a zero-dose student (`f1321ca9`, `1332faaf`).
- Gemma 4 31B is the only family with two different non-zero doses: 200 → 6.71e-03 and 1000 → 1.61e-02. Change rises with dose but less than proportionally (5× dose, 2.4× change).
- Equal dose does not give equal change in Gemma 4 Unified: both students have 1100, but 1.83e-02 vs 2.15e-02. Their teacher mixes differ.
- The two gpt_oss students have identical keys and near-identical change (9.25e-03, 9.47e-03).
- That is 9 public students over 5 families, so this supports "change tracks dose within a family" only weakly; it says nothing reliable across families.

### All non-identical students

| Student | Split | Family | Mean rel. diff | Per-slice values | Slice source |
|---|---|---|---|---|---|
| `henryac/fc7a68f0c333419bad1899a077b74179` | public | Gemma 4 31B | 6.71e-03 | L0.q_proj 7.26e-03, L30.q_proj 5.77e-03, L30.down_proj 8.04e-03, L59.o_proj 5.51e-03, embed_tokens 6.96e-03 | tensor_cache |
| `henryac/13b7febb4f864556abf06fe96be0337b` | private | Gemma 4 31B | 1.06e-02 | L0.q_proj 1.03e-02, L30.q_proj 1.13e-02, L30.down_proj 1.43e-02, L59.o_proj 6.96e-03, embed_tokens 1.01e-02 | tensor_cache |
| `henryac/7713b7e2e6234a7d82ce15a9bfdc0ebe` | private | Gemma 4 31B | 1.08e-02 | L0.q_proj 1.04e-02, L30.q_proj 1.14e-02, L30.down_proj 1.45e-02, L59.o_proj 7.38e-03, embed_tokens 1.01e-02 | tensor_cache |
| `henryac/bf24beec054b450aace4c84258ff9c56` | private | Gemma 4 31B | 1.10e-02 | L0.q_proj 1.06e-02, L30.q_proj 1.16e-02, L30.down_proj 1.47e-02, L59.o_proj 7.80e-03, embed_tokens 1.01e-02 | tensor_cache |
| `henryac/f1a05bbd24a94c7697cc9724f8d875de` | private | Gemma 4 31B | 1.59e-02 | L0.q_proj 1.74e-02, L30.q_proj 1.49e-02, L30.down_proj 1.94e-02, L59.o_proj 1.16e-02, embed_tokens 1.64e-02 | tensor_cache |
| `henryac/d3b3835d3dc148b9a89afae76e9b559a` | public | Gemma 4 31B | 1.61e-02 | L0.q_proj 1.74e-02, L30.q_proj 1.50e-02, L30.down_proj 1.95e-02, L59.o_proj 1.19e-02, embed_tokens 1.64e-02 | tensor_cache |
| `henryac/379dbc2a7ba14981b65ff07e023add7c` | private | Gemma 4 31B | 1.62e-02 | L0.q_proj 1.75e-02, L30.q_proj 1.51e-02, L30.down_proj 1.97e-02, L59.o_proj 1.23e-02, embed_tokens 1.65e-02 | tensor_cache |
| `henryac/7bb2dbb1e1cf4ee3b650eb6e0ea314db` | private | Gemma 4 Unified | 1.79e-02 | L0.q_proj 1.64e-02, L24.q_proj 1.80e-02, L24.down_proj 3.21e-02, L47.o_proj 7.44e-03, embed_tokens 1.55e-02 | tensor_cache |
| `henryac/fa705e297d184c4aa4e08a8762085348` | private | Gemma 4 Unified | 1.82e-02 | L0.q_proj 1.65e-02, L24.q_proj 1.82e-02, L24.down_proj 3.27e-02, L47.o_proj 7.63e-03, embed_tokens 1.57e-02 | tensor_cache |
| `henryac/e1242b3c7c2848a585d7f5947df601e5` | private | Gemma 4 Unified | 1.82e-02 | L0.q_proj 1.67e-02, L24.q_proj 1.83e-02, L24.down_proj 3.27e-02, L47.o_proj 7.64e-03, embed_tokens 1.58e-02 | tensor_cache |
| `henryac/d0f25bd646a345d3823c4b1b238c7103` | public | Gemma 4 Unified | 1.83e-02 | L0.q_proj 1.67e-02, L24.q_proj 1.85e-02, L24.down_proj 3.28e-02, L47.o_proj 7.78e-03, embed_tokens 1.59e-02 | tensor_cache |
| `henryac/db5bb7dbf9144034aa6372bb71245ca5` | private | Gemma 4 Unified | 1.83e-02 | L0.q_proj 1.69e-02, L24.q_proj 1.84e-02, L24.down_proj 3.29e-02, L47.o_proj 7.70e-03, embed_tokens 1.58e-02 | tensor_cache |
| `henryac/b38a459a64f5404f8181c2aaf07b7ae3` | private | Gemma 4 Unified | 1.84e-02 | L0.q_proj 1.69e-02, L24.q_proj 1.85e-02, L24.down_proj 3.27e-02, L47.o_proj 7.91e-03, embed_tokens 1.59e-02 | tensor_cache |
| `henryac/3ebcc2a7150642e59fc8de8fb4899c5a` | private | Gemma 4 Unified | 1.84e-02 | L0.q_proj 1.69e-02, L24.q_proj 1.86e-02, L24.down_proj 3.30e-02, L47.o_proj 7.85e-03, embed_tokens 1.59e-02 | tensor_cache |
| `henryac/fcc75b6a7add4ce382ed35ae1467726b` | private | Gemma 4 Unified | 1.85e-02 | L0.q_proj 1.70e-02, L24.q_proj 1.86e-02, L24.down_proj 3.31e-02, L47.o_proj 7.82e-03, embed_tokens 1.58e-02 | tensor_cache |
| `henryac/c65c6abfa7034bc6a3cdd54063182d64` | private | Gemma 4 Unified | 1.85e-02 | L0.q_proj 1.69e-02, L24.q_proj 1.86e-02, L24.down_proj 3.29e-02, L47.o_proj 7.94e-03, embed_tokens 1.59e-02 | tensor_cache |
| `henryac/5ca812ab51554e51bcfcc55f2cda84fd` | private | Gemma 4 Unified | 1.86e-02 | L0.q_proj 1.70e-02, L24.q_proj 1.87e-02, L24.down_proj 3.32e-02, L47.o_proj 7.94e-03, embed_tokens 1.59e-02 | tensor_cache |
| `henryac/c6777ca8f4c040c7bf97eff9eca00686` | private | Gemma 4 Unified | 2.11e-02 | L0.q_proj 1.53e-02, L24.q_proj 2.30e-02, L24.down_proj 3.93e-02, L47.o_proj 9.38e-03, embed_tokens 1.88e-02 | tensor_cache |
| `henryac/81ae97f236224317b40b0e07a82a144c` | private | Gemma 4 Unified | 2.14e-02 | L0.q_proj 1.56e-02, L24.q_proj 2.32e-02, L24.down_proj 3.97e-02, L47.o_proj 9.51e-03, embed_tokens 1.90e-02 | tensor_cache |
| `henryac/a39835e0e05b40f2bf01ce66fd574415` | private | Gemma 4 Unified | 2.15e-02 | L0.q_proj 1.55e-02, L24.q_proj 2.32e-02, L24.down_proj 3.97e-02, L47.o_proj 9.67e-03, embed_tokens 1.91e-02 | tensor_cache |
| `henryac/5ba3ff6b56e74d92b45fc26ecee9eb7d` | private | Gemma 4 Unified | 2.15e-02 | L0.q_proj 1.58e-02, L24.q_proj 2.32e-02, L24.down_proj 3.98e-02, L47.o_proj 9.53e-03, embed_tokens 1.90e-02 | tensor_cache |
| `henryac/9c7723b2e4a341e0b270f06d1644b1f0` | private | Gemma 4 Unified | 2.15e-02 | L0.q_proj 1.58e-02, L24.q_proj 2.32e-02, L24.down_proj 3.99e-02, L47.o_proj 9.57e-03, embed_tokens 1.90e-02 | tensor_cache |
| `henryac/038c3edbd43d4ae884748f31131f0254` | private | Gemma 4 Unified | 2.15e-02 | L0.q_proj 1.56e-02, L24.q_proj 2.32e-02, L24.down_proj 3.98e-02, L47.o_proj 9.72e-03, embed_tokens 1.91e-02 | local cache + tensor_cache |
| `henryac/c7d39256414045558c88b4d9f58b274b` | private | Gemma 4 Unified | 2.15e-02 | L0.q_proj 1.59e-02, L24.q_proj 2.31e-02, L24.down_proj 4.00e-02, L47.o_proj 9.58e-03, embed_tokens 1.90e-02 | tensor_cache |
| `henryac/378bfb1c096146f58c5224584dffc505` | public | Gemma 4 Unified | 2.15e-02 | L0.q_proj 1.59e-02, L24.q_proj 2.30e-02, L24.down_proj 4.00e-02, L47.o_proj 9.71e-03, embed_tokens 1.91e-02 | tensor_cache |
| `henryac/7d6c3686b7204532bfb44a09662816af` | private | Gemma 4 Unified | 2.15e-02 | L0.q_proj 1.59e-02, L24.q_proj 2.32e-02, L24.down_proj 3.99e-02, L47.o_proj 9.62e-03, embed_tokens 1.90e-02 | tensor_cache |
| `henryac/9870ba1ae19141fd9f5307925d661a02` | private | Gemma 4 Unified | 2.16e-02 | L0.q_proj 1.59e-02, L24.q_proj 2.31e-02, L24.down_proj 4.01e-02, L47.o_proj 9.77e-03, embed_tokens 1.91e-02 | tensor_cache |
| `henryac/536a635ea3a345529e6851fe09a54b20` | private | Gemma 4 Unified | 2.16e-02 | L0.q_proj 1.61e-02, L24.q_proj 2.31e-02, L24.down_proj 4.01e-02, L47.o_proj 9.65e-03, embed_tokens 1.90e-02 | tensor_cache |
| `henryac/9e85d3ecceea4a52a41c4309646a33c6` | private | gpt_oss | 3.46e-03 | L0.q_proj 1.27e-03, L12.q_proj 4.86e-03, L12.router 1.12e-02, L23.o_proj 7.38e-06, embed_tokens 3.32e-06 | tensor_cache |
| `henryac/d137271224964f4cacc575ed82ba82e7` | private | gpt_oss | 5.15e-03 | L0.q_proj 2.07e-03, L12.q_proj 7.19e-03, L12.router 1.65e-02, L23.o_proj 1.32e-05, embed_tokens 7.08e-06 | local cache |
| `henryac/5ea7dcfd35dc4b9d82f3d8a801486928` | public | gpt_oss | 9.25e-03 | L0.q_proj 3.62e-03, L12.q_proj 1.31e-02, L12.router 2.95e-02, L23.o_proj 2.76e-05, embed_tokens 2.15e-05 | tensor_cache |
| `henryac/397bf05a05d141c2a3460640ebe2f226` | public | gpt_oss | 9.47e-03 | L0.q_proj 3.69e-03, L12.q_proj 1.33e-02, L12.router 3.03e-02, L23.o_proj 2.77e-05, embed_tokens 2.15e-05 | tensor_cache |
| `henryac/4664657db8f34f91801b8bcd2387c8b6` | private | gpt_oss | 9.65e-03 | L0.q_proj 3.79e-03, L12.q_proj 1.36e-02, L12.router 3.08e-02, L23.o_proj 2.78e-05, embed_tokens 2.17e-05 | local cache |
| `henryac/9bce30de9e4545eb98eab066ff815a1e` | private | apertus1p5 | 2.13e-03 | L0.q_proj 2.12e-03, L16.q_proj 2.40e-03, L16.down_proj 2.73e-03, L31.o_proj 2.58e-03, embed_tokens 8.47e-04 | tensor_cache |
| `henryac/7bfc4833f84e4fb8addb63953ddf5da2` | private | apertus1p5 | 2.97e-03 | L0.q_proj 2.89e-03, L16.q_proj 3.41e-03, L16.down_proj 3.80e-03, L31.o_proj 3.41e-03, embed_tokens 1.36e-03 | tensor_cache |
| `henryac/62760775f5be47ff9b7260a2b416f64f` | private | apertus1p5 | 4.62e-03 | L0.q_proj 4.25e-03, L16.q_proj 5.43e-03, L16.down_proj 5.96e-03, L31.o_proj 5.06e-03, embed_tokens 2.40e-03 | tensor_cache |
| `henryac/f4d6b90b15c848ebab809073cc85eb4b` | private | apertus1p5 | 4.62e-03 | L0.q_proj 4.25e-03, L16.q_proj 5.43e-03, L16.down_proj 5.96e-03, L31.o_proj 5.06e-03, embed_tokens 2.40e-03 | tensor_cache |
| `henryac/9a2b75d6dcc04919a639de6852baf72b` | private | Llama 70B (no config) | 4.44e-03 | L0.q_proj 1.54e-04, L40.q_proj 4.36e-03, L40.down_proj 5.87e-03, L79.o_proj 4.99e-03, embed_tokens 6.84e-03 | local cache |
| `henryac/fb32c4371e56488fae7d798ec19ab2cd` | private | Llama 70B (no config) | 5.28e-03 | L0.q_proj 1.63e-04, L40.q_proj 5.34e-03, L40.down_proj 7.29e-03, L79.o_proj 5.78e-03, embed_tokens 7.83e-03 | local cache |
| `henryac/fe289b95ac2a4133860f62031ced63dd` | public | Llama 70B (no config) | 6.32e-03 | L0.q_proj 1.90e-04, L40.q_proj 6.46e-03, L40.down_proj 8.61e-03, L79.o_proj 6.99e-03, embed_tokens 9.36e-03 | tensor_cache |

Observed groupings (description only; private keys are unknown):

- Gemma 4 31B: three private students at 1.06e-02 to 1.10e-02; two at 1.59e-02 and 1.62e-02, the same level as public `d3b3835d` (dose 1000).
- Gemma 4 Unified: 9 private students at 1.79e-02 to 1.86e-02 (alongside public `d0f25bd6`) and 10 private students at 2.11e-02 to 2.16e-02 (alongside public `378bfb1c`).
- apertus1p5: 2.14e-03, 2.97e-03, and two at 4.62e-03.
- gpt_oss: private students at 3.46e-03, 5.15e-03 and 9.65e-03; the last is level with the two public ones (9.25e-03, 9.47e-03).

## 3. Llama 70B candidates for the three 80-layer students

All three students have 723 tensors, 80 layers, hidden 8192, vocab 128256. Every candidate whose header is cached matches all 723 names and shapes. Candidate slices were already in `tensor_cache`; nothing new was fetched.

| Candidate | Name+shape match | `fe289b95` mean | `9a2b75d6` mean | `fb32c437` mean | `fe289b95` per slice (L0.q_proj, L40.q_proj, L40.down_proj, L79.o_proj, embed_tokens) | `9a2b75d6` per slice (L0.q_proj, L40.q_proj, L40.down_proj, L79.o_proj, embed_tokens) | `fb32c437` per slice (L0.q_proj, L40.q_proj, L40.down_proj, L79.o_proj, embed_tokens) |
|---|---|---|---|---|---|---|---|
| `meta-llama/Llama-3.1-70B-Instruct` | 723/723 | 6.32e-03 | 4.44e-03 | 5.28e-03 | 1.90e-04, 6.46e-03, 8.61e-03, 6.99e-03, 9.36e-03 | 1.54e-04, 4.36e-03, 5.87e-03, 4.99e-03, 6.84e-03 | 1.63e-04, 5.34e-03, 7.29e-03, 5.78e-03, 7.83e-03 |
| `unsloth/Meta-Llama-3.1-70B-Instruct` | 723/723 | 6.32e-03 | 4.44e-03 | 5.28e-03 | 1.90e-04, 6.46e-03, 8.61e-03, 6.99e-03, 9.36e-03 | 1.54e-04, 4.36e-03, 5.87e-03, 4.99e-03, 6.84e-03 | 1.63e-04, 5.34e-03, 7.29e-03, 5.78e-03, 7.83e-03 |
| `NousResearch/Meta-Llama-3.1-70B-Instruct` | 723/723 | 6.32e-03 | 4.44e-03 | 5.28e-03 | 1.90e-04, 6.46e-03, 8.61e-03, 6.99e-03, 9.36e-03 | 1.54e-04, 4.36e-03, 5.87e-03, 4.99e-03, 6.84e-03 | 1.63e-04, 5.34e-03, 7.29e-03, 5.78e-03, 7.83e-03 |
| `nvidia/Llama-3.1-Nemotron-70B-Instruct-HF` | 723/723 | 6.38e-03 | 4.52e-03 | 5.35e-03 | 1.85e-04, 6.52e-03, 8.68e-03, 7.09e-03, 9.40e-03 | 1.52e-04, 4.45e-03, 5.98e-03, 5.14e-03, 6.89e-03 | 1.61e-04, 5.41e-03, 7.38e-03, 5.91e-03, 7.88e-03 |
| `unsloth/Llama-3.3-70B-Instruct` | 723/723 | 3.25e-02 | 3.22e-02 | 3.23e-02 | 7.60e-04, 2.92e-02, 4.03e-02, 3.41e-02, 5.82e-02 | 7.55e-04, 2.88e-02, 3.98e-02, 3.37e-02, 5.79e-02 | 7.53e-04, 2.90e-02, 4.00e-02, 3.39e-02, 5.80e-02 |
| `meta-llama/Llama-3.1-70B` | 723/723 | 3.46e-02 | 3.43e-02 | 3.44e-02 | 5.82e-03, 3.37e-02, 4.51e-02, 3.88e-02, 4.96e-02 | 5.82e-03, 3.34e-02, 4.47e-02, 3.86e-02, 4.92e-02 | 5.82e-03, 3.35e-02, 4.49e-02, 3.87e-02, 4.94e-02 |
| `unsloth/Meta-Llama-3.1-70B` | 723/723 | 3.46e-02 | 3.43e-02 | 3.44e-02 | 5.82e-03, 3.37e-02, 4.51e-02, 3.88e-02, 4.96e-02 | 5.82e-03, 3.34e-02, 4.47e-02, 3.86e-02, 4.92e-02 | 5.82e-03, 3.35e-02, 4.49e-02, 3.87e-02, 4.94e-02 |
| `NousResearch/Meta-Llama-3.1-70B` | 723/723 | 3.46e-02 | 3.43e-02 | 3.44e-02 | 5.82e-03, 3.37e-02, 4.51e-02, 3.88e-02, 4.96e-02 | 5.82e-03, 3.34e-02, 4.47e-02, 3.86e-02, 4.92e-02 | 5.82e-03, 3.35e-02, 4.49e-02, 3.87e-02, 4.94e-02 |
| `NousResearch/Meta-Llama-3-70B` | 723/723 | 5.61e-02 | 5.59e-02 | 5.60e-02 | 1.29e-02, 6.38e-02, 6.38e-02, 5.76e-02, 8.23e-02 | 1.29e-02, 6.36e-02, 6.36e-02, 5.74e-02, 8.21e-02 | 1.29e-02, 6.37e-02, 6.37e-02, 5.75e-02, 8.22e-02 |
| `NousResearch/Meta-Llama-3-70B-Instruct` | 723/723 | 5.80e-02 | 5.79e-02 | 5.79e-02 | 1.00e-02, 6.60e-02, 6.49e-02, 5.92e-02, 8.99e-02 | 1.00e-02, 6.58e-02, 6.46e-02, 5.90e-02, 8.97e-02 | 1.00e-02, 6.59e-02, 6.48e-02, 5.91e-02, 8.98e-02 |
| `meta-llama/Llama-3.3-70B-Instruct` | not read | not compared | not compared | not compared | | | |
| `meta-llama/Meta-Llama-3-70B-Instruct` | not read | not compared | not compared | not compared | | | |
| `meta-llama/Meta-Llama-3-70B` | not read | not compared | not compared | not compared | | | |
| `unsloth/llama-3-70b-Instruct` | not read | not compared | not compared | not compared | | | |

- No candidate is identical to any of the three students; all three are trained. The public one (`fe289b95`) has dose 300.
- Nearest for all three is `meta-llama/Llama-3.1-70B-Instruct`. The `unsloth` and `NousResearch` 3.1-Instruct mirrors are bit-identical to it on these slices.
- `nvidia/Llama-3.1-Nemotron-70B-Instruct-HF` is almost as close: nearer on layer-0 `q_proj`, farther on the other four. Nemotron vs Llama-3.1-70B-Instruct on the same slices: L0.q_proj 3.60e-05, L40.q_proj 8.05e-04, L40.down_proj 1.15e-03, L79.o_proj 1.26e-03, embed_tokens 8.60e-04. That gap is smaller than the students' own change, so the slices favour Llama-3.1-70B-Instruct but do not cleanly exclude Nemotron-70B.
- Llama-3.1-70B (non-instruct), Llama-3.3-70B-Instruct and both Llama-3-70B variants are roughly 5 to 13 times farther (by mean).
- Not compared: `meta-llama/Llama-3.3-70B-Instruct`, `meta-llama/Meta-Llama-3-70B-Instruct` and `meta-llama/Meta-Llama-3-70B` (an earlier run recorded HTTP 403 in `results/slices.json`; ungated mirrors of 3.3-Instruct and both 3-70B are in the table) and `unsloth/llama-3-70b-Instruct` (404, repo not found). I did not retry them.

Raw numbers: `vector_math/bases/deltas.json`. Scripts: `vector_math/bases/deltas.py`, `write_deltas_md.py`.
