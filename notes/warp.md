# Method I: WARP weight-space mixture recovery (tier 2)

Code: `src/experiments/tier2_warp/` (`trajectory.py` queue task, `analyze.py` CPU readout).

## The paper

Huang, Goyal, Cooper, Sala, "WARP: Weight-Space Analysis for Recovering Training Data
Portfolios", arXiv 2607.01686 (ICML 2026 workshop). Read from the arXiv HTML.

- **Setting.** Given θ_base, a released fine-tune θ_ref and a labelled probe set drawn
  from the K candidate domains, estimate the training mixture π* on the K-simplex.
  The paper's domains are class labels of SNLI, AG News, Yelp and Yahoo, with BERT-base
  and GPT-2-small. It does not test LLM data mixtures or token amounts.
- **Simulated trajectory.** T = 15 pseudo-checkpoints from a merge of base and
  fine-tune: LERP θ̃_t = (1−α_t)θ_base + α_t θ_ref, or SLERP or TIES. Direction
  v_t = θ_ref − θ̃_t.
- **Footprint.** Per probe sample, the mimic score
  m_it = ⟨−∇ℓ(x_i; θ̃_t), v_t⟩ / ‖v_t‖, min-max normalised over samples at each t,
  then averaged per domain into M ∈ R^{K×T}. It uses the full gradient, with no layer
  or tensor selection and no SVD.
- **Readout.**
  - Unsupervised: π̂ = softmax_k(mean_t M[k,t] / τ). τ is not given.
  - Supervised: a 2-layer MLP from M to the simplex, trained on footprints of
    reference fine-tunes with known mixtures. The experiments use 40 full fine-tunes
    per (dataset, architecture) on 5,000 examples each, with 5-fold CV.
- **Accuracy (MAE on π).** Supervised: 0.046 (BERT), 0.104 (GPT-2). Unsupervised:
  0.086 (BERT), 0.127 (GPT-2). No compute figures are given.

### Applying WARP to distillation students

- With LERP, v_t = (1−α_t)ΔW, so v_t/‖v_t‖ = ΔW/‖ΔW‖ at every t, and
  m_it = −(dℓ_i/dα)/‖ΔW‖. Finite differences of per-text NLL across an α grid give
  the footprint exactly, so the task runs forward passes only.
- Averaged over t, the raw score is (ℓ_base − ℓ_student)/‖ΔW‖. At teacher level this
  is the base-referenced dataset-inference signal that scored 50.99 in tier01. Only
  the per-t normalisation and the trajectory shape are new.
- Domains: the 4 capabilities, with all 8 teachers' frozen-corpus answers as probes
  (1457 texts).
- WARP gives proportions only. It has no route to absolute token amounts.
- **Supervised projector: skipped.** It needs about 40 reference fine-tunes of each base
  on known capability mixtures. The frozen corpus is ~1.5k texts, against 100-250M
  tokens per real cell. Even at 1M tokens each, 40 runs per base family x 3 families
  is tens of GPU-hours and would not reach the real regime. That does not fit by
  00:15 UTC.

## Status at handback (22:16 UTC): partial, gate not yet reached

GPU: 2 smoke tasks (2333e139 gpt-oss, a09d48af Gemma-12B, about 6 GPU-min). Full
trajectory runs queued, 7 alphas (0, 1/6, ..., 1) on all 1457 texts: fd0cffe7 (378bfb1c),
41875684 (d0f25bd6), 5bff5c76 (d3b3835d), fec46887 (fc7a68f0). Estimate: about 15-30
GPU-min each, under 2 GPU-hours in total. The smoke check matches tier01 NLL exactly at
both ends: alpha 0 equals the base and alpha 1 equals the student, to 4 decimals.

Null control 1332faaf: ‖ΔW‖/‖W‖ = 0 exactly on 4 sampled tensors (q_proj L0,
down_proj L24, o_proj L47, embed). 378bfb1c is at 1e-2 to 4e-2, and its full ‖ΔW‖ is
36.7. The footprint for 1332faaf is 0/0: there is no signal to read.

### Endpoint readout (t-averaged, from the tier01 NLL; no GPU)

Capability shares: per teacher, a 4-way share of the mean NLL drop, then averaged over
teachers. Label-permutation sd ≈ 0.01 for Gemma and 0.10 for gpt-oss.

| Student | reasoning | math | IF | agentic | Dev key (M tokens) |
|---|---|---|---|---|---|
| 397bf05a | 0.36 | 0.56 | 0.05 | 0.03 | 0 / 100 / 96 / 100 |
| 5ea7dcfd | 0.42 | 0.53 | 0.04 | 0.01 | sealed |
| 378bfb1c | 0.27 | 0.12 | 0.32 | 0.29 | 250 / 250 / 350 / 250 |
| d0f25bd6 | 0.27 | 0.12 | 0.32 | 0.29 | sealed |
| d3b3835d | 0.14 | 0.19 | 0.64 | 0.04 | 250 each |
| fc7a68f0 | 0.26 | 0.13 | 0.44 | 0.17 | sealed |
| 1332faaf, f1321ca9 | 0 drop | | | | null |

- The capability shares are wrong on both checks that can discriminate:
  - 397bf05a puts the most weight on reasoning, which it never trained on, and about 0 on
    IF and agentic, where it trained 96-100M tokens. Its NLL rises on those two.
  - d3b3835d gives agentic 0.04 despite 250M agentic tokens.
- The twins come out identical, so the shares track how the probe texts respond, not the
  mixture.

### Per category: teacher rank inside each capability

Domains are the 8 teachers within one capability (endpoint, min-max normalised). The
table gives the rank of each true teacher (1-8, chance 4.5).

| Capability | 378bfb1c | d3b3835d | 397bf05a | Mean rank |
|---|---|---|---|---|
| reasoning | 4 | 2 | (none) | 3.0 |
| math | 1 | 4 | 2 | 2.3 |
| IF | 1, 2 | 3 | 3 | 2.25 |
| agentic | 2 | 6 | 5 | 4.3 |

- Overall mean rank is 2.9, against 4.5 for chance.
- This is inflated by the learnability confound from tier01: beam, ergo and inkling rank
  near the top for every student, and they are the true teachers in several cells.
- Agentic shows nothing.
- This is the same signal as tier01 dataset inference run 1, which scored 50.99.

### Verdict so far

The unsupervised WARP readout does not recover capability mixtures at the endpoint. The
trajectory runs test whether the per-t shape changes that; results are pending. WARP
gives no absolute token amounts. The supervised projector is out of budget (see above).
No predictions/warp.json was produced and no dry run was made. OpenRouter cost: $0.
