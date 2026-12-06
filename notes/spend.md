# OpenRouter spend log

Team02 key, $500 limit. The key is shared: the vector_math pilot (a teammate) bills the same key.
Gate: stop and ask before any run estimated above 40% of the remaining budget.

| time (UTC) | run | estimate | billed | key remaining after |
|---|---|---:|---:|---:|
| 2026-12-05 20:40 | start of tier01 work (key already used by teammate's pilot) | — | — | $499.27 |
| 2026-12-05 20:47 | vector_math pilot teacher corpus, 8 teachers x 150 prompts (teammate's run, reused read-only, not ours) | — | $1.58 so far | — |
| 2026-12-05 20:52 | tier01 agentic teacher corpus, 8 teachers x 50 prompts (incl. 3-prompt pilot at $0.035) | $0.60 | $0.22 | — |
| 2026-12-05 20:58 | check: vector_math pilot total $2.13 (teammate); key total usage $4.03 | — | — | $495.97 |
| 2026-12-05 21:50 | check: key total usage (all users of the key; tier01 own spend still $0.22) | — | — | $493.66 |
| 2026-12-05 22:03 | check before tier2 (all users of the key) | — | — | $493.41 |
| 2026-12-05 22:10 | tier2 G logit_kl: logprob support probe + teacher top-20 logprobs on a capability-stratified subset (ledger outputs/tier2_logit_kl/spend.json) | under $25 cap | $1.66 | — |
| 2026-12-05 22:10 | tier2 H llm_dna, I warp: no API calls | $0 | $0 | — |
| 2026-12-05 22:30 | check: key total usage $16.70 (all users of the key; tier2 ledgers account for $1.66 of the $10.11 rise since 22:03; the rest is not from tier2 ledgers, likely other users of the key) | — | — | $483.30 |
| 2026-12-05 23:25 | agentic_decisions teachers: plain on q-set (8 x 120) + native on 158 native_ok probes (8 x 158), incl. 16 large3 429 retries (ledger outputs/agentic_decisions/spend.json, includes $0.035 smoke) | $1.50 | $2.11 | — |
| 2026-12-05 23:29 | check: key total usage $27.55 (all users of the key) | — | — | $472.45 |
| 2026-12-05 23:55 | agentic_decisions teachers: multi-turn elicit.jsonl, 8 x 151 (beam rerun after a provider 400, large3 429 retries) | $1.00 | $0.70 | — |
| 2026-12-06 00:12 | final tier2 check: key total usage $37.35 (all users of the key); tier2 own spend $1.66 total | — | — | $462.65 |
