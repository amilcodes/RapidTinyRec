# Research plan: how fast can LLM-based generative recommendation go?

Working title: **"Beam search is optional: certified exact and roofline-bound inference for
LLM-based generative recommenders."**

## Current best results (2026-11-08)

Batch 1, frozen 500-user Office cohort, FP16, one CUDA graph per request; quality on all test users.

| decoder | A6000 ms | H100 ms | Office HR@10 | notes |
|---|---:|---:|---:|---|
| HF `generate`, FP32 (reference decode) | 868.8 | — | 0.1589 | MiniOneRec beam-50 |
| speedrun engine, FP16, MiniOneRec semantics | 26.2 | 8.5 | 0.1587 | top-1 = FP32 500/500 |
| certified exact (three-stage, M=64) | 14.4 | 5.6 | 0.1650 / 0.1700 | trie / tuned codebook |
| certified exact, trie, multi-child only (M=16) + Triton prompt attention | 13.25 | 4.37 | 0.1652 | no learned parts; FP32 brute-force check: 0 violations |
| + late entry for the third code (bridge, layer 22) | 8.98 | 3.16–3.32 | 0.1669 | bridge trained on validation only |
| **codebook(a,b)+trie(c) scoring, w_c=0.75, + late entry** | **9.02** | **3.08** | **0.1712** | ΔHR@10 +1.23 [+0.66, +1.81] vs reference |
| certified top-500 + late entry | 10.6 | 3.8 | — | MiniOneRec beam-500: 83.2 / 18.1 ms |

Throughput (H100, certified top-10 + late entry): 1,447 users/s at B=64. Late entry is lossless on HR@10 and
NDCG@10 on both datasets (Office 6 of 28 layers, Industrial 10). Details and every number's run: below.

## What the literature review says (Nov 2026)

See `lit_ledger.md`, `architecture_directions.md`, `kernel_techniques.md`.

- Every *systems* mechanism we used to go 869 → 115 → 57 ms already has 2025–26
  precedent: shared prefix KV (xGR, NVIDIA SID-GR, GR4AD, GRACE), GPU trie tables (STATIC,
  FlashTrie, FlashRec), whole-loop CUDA graphs (GRACE, FlashRec), restricted LM head
  (FlashRec), FP8 (OneRec-V2, GR4AD). These are lineage, not contributions.
- Prefill-only / distilled SID heads are taken (NEZHA WWW'26, SID-MLP 2605.12617, Deco
  2610.32980).
- **Open**:
  1. *Certified exact top-K search* for LLM-based SID GR. DiGR (2602.07847) showed
     brute-force exhaustive scoring beats beam-50 on NDCG but needed 5 s/user; 2611.01072
     measured beam's first-step losses for TIGER offline. Nobody makes exact search *fast*.
  2. *Scoring semantics*: engines disagree (full-vocab+mask, codebook-restricted
     log-softmax, mask-before-softmax, `ignore_eos` dropping the suffix) and nobody has
     measured the ranking effect.
  3. *Weight-only INT8/INT4* effect on GR ranking (only FP8 W8A8 studied).
  4. A reproducible *batch-1 ladder* with a correctness gate at every rung.

## Contributions (target)

1. **Cost model.** At batch 1 an LLM recommender is weight-read-bound: latency ≈
   (#sequential forwards) × (weight bytes) / BW, nearly independent of beam width up to
   ~150–200 rows. So the levers are forward count, bytes per forward, and kernel overhead.
2. **Speedrun engine.** Hand-written Qwen2 forward + device-resident constrained beam +
   fused forced-suffix forward, one CUDA graph per request. Ladder from HF (869 ms) with
   precision-separated fidelity gates (FP32 rank-exact vs historical reference; BF16/FP16 by
   overlap + HR/NDCG).
3. **Certified exact search ("beam-free GR").** All log-probs ≤ 0 ⇒ lp(a)+lp(b|a) is an
   admissible bound on any item under (a,b). Forward 1 = prefill → lp(a); forward 2 = all
   88 valid first codes as tree nodes → lp(b|a) for all 2,488 prefixes; forward 3 =
   teacher-force [b,c,\n] for the N best-bounded items → exact five-term scores. If the
   K-th exact score ≥ best unexpanded bound, the top-K is provably the global optimum of the
   model's own objective. Same or fewer forwards than beam-50, no search error.
4. **Search error measurement.** Beam-50 vs exhaustive exact on 500 users (search recall@K,
   quality of the exact optimum vs beam's).
5. **Scoring-semantics study.** Full-vocab vs codebook-restricted vs trie-renormalized ×
   with/without forced suffix; effect on HR/NDCG and on #forwards.
6. **Precision/quantization frontier.** FP32 / TF32 / FP16 / BF16 / W8A16 / W4A16 (and FP8
   on L40S): latency vs rank fidelity vs HR/NDCG.
7. **Throughput.** Users/s vs batch size on one A6000; the batch>4 regime turns
   compute-bound.

## Status log (chronological, night of 2026-11-06/07)

- Speedrun engine (eager) reproduces FP32 reference 50/50 ranks on MPS
  (scores within 4e-5), batched + padded too. FP16 needs q pre-scaling (Qwen bias overflow);
  then FP16 is ~20× closer to FP32 than BF16 (max score error 0.05 vs 0.9).
- A6000 smoke, BF16, CUDA graph, no compile: **41.3 ms median / 41.9 p95**
  (prior BF16 stack 56.5). Full Office test (4,866): HR@10 0.158, NDCG@10 0.124.
  Throughput 23.9 users/s (B=1), 57.7 (B=8).
- Kernel profile (BF16, eager, per request): ~24 ms GEMM (≈65% of A6000 peak BW),
  ~14 ms in ~4,000 tiny elementwise kernels (RMSNorm/RoPE/attention glue), ~3–4 ms full-vocab
  LM head (152k rows, 3 calls). ⇒ levers: fusion (compile + Triton beam attention), weight
  bytes (INT8/INT4), restricted LM head.
- Exact search (BF16, single-bound variant, N=32 items): **32.4 ms** vs beam 41.3 ms
  (3 forwards vs 4); full test HR@10 **0.165 vs 0.158**, NDCG@10 0.127 vs 0.124. Top-1
  certified for 96% of users, top-10 for 5% (U2 bound is loose under full-vocab scoring).
  BF16 noise (max score error vs FP32 ≈3.6) makes BF16 certification/exhaustive comparisons
  unreliable → science runs moved to FP32.
- Local FP32: under trie-renormalized scoring the 3-stage exact search certifies
  top-20 for every test user; under full-vocab scoring certification mostly stops at
  top-1/5 because item scores fall off steeply (e.g. −0.04, −11.8, −24.4) and beam missed a
  better 3rd item (−24.4 vs beam −27.2) — real beam search error.
- torch.compile (qkv/post fused) BF16 beam: **35.2 ms** (from 41.3).
- **Search-error-helps signal.** BF16 exact search, full-vocab scoring, paired bootstrap
  over 4,866 users: N=32 HR@10 0.1652 vs N=64 0.1599 (Δ −0.53 pt [−0.95, −0.14]) vs
  N=128 0.1587 (Δ −0.66 [−1.11, −0.23]); NDCG@10 likewise. Items are admitted by the prefix
  bound lp(a)+lp(b|a) and ranked by the full five-term score; admitting more items (closer
  to the true argmax) *hurts*. Hypothesis: the c-level and forced \n/EOS terms of the
  full-vocabulary objective are mis-calibrated for ranking (cf. Stahlberg & Byrne 2019 for NMT).
  Test: FP32 sweep over scoring rules (full / no-suffix / codebook / trie) × (beam / exact).
- **Certificate validated in FP32** (exact N=64 vs brute-force scoring of all 3,444
  SIDs, 100 users): 0 violations among 23 certified-top-10 users; top-1 = global optimum for
  100%. The FP32 beam-50 reference returns a non-optimal top-1 for 3/500 cohort users.
  FP32 full-test quality matches BF16 (HR@10 0.1595 vs 0.1599 at N=64).
- Throughput (compiled BF16 beam): 23.9 users/s at B=1 → 71.5 (B=16) → 76.7 (B=32)
  → 77.9 (B=64); compute-bound above B≈8 (≈63% of A6000 BF16 peak).
- Added: trie-level prefill fusion (prompt + all first-level trie nodes in one forward;
  rank-identical, FP32 score diff ≤3e-5), FP8 W8A8 (L40S), roofline microbenchmark,
  Industrial & Scientific checkpoint (48 / 2,295 / 3,670 trie nodes; 4,533 test users),
  exhaustive FP32 dumps for both datasets (queued), λ-rescoring with cross-fitting.
- sweepA: new engine FP32 (graph, uncompiled) **98.8 ms** vs prior FP32 stack 114.8;
  forced-suffix fusion is worth **10 ms** (BF16: 51.3 separate → 41.3 fused); dropping the
  suffix (3 forwards) 30.3 ms.
- **Quality vs the FP32 MiniOneRec reference decode (paired bootstrap, 4,866 users):**
  BF16 beam ΔHR@10 −0.10 pt [−0.27, +0.06] (free); no-suffix beam ΔNDCG@10 +0.36 [+0.13, +0.61];
  prefix-filtered exact N=16 ΔHR@10 **+0.70 [+0.12, +1.29]**, ΔHR@5 +0.66 [+0.29, +1.05],
  ΔNDCG@10 +0.36 [+0.13, +0.60]; N=32 ΔHR@10 +0.64 [+0.21, +1.09]. Under no-suffix scoring
  beam-50 and certified exact search give identical HR@10 (0.16235) → there, the scoring rule,
  not the search, is what matters. Table: `results/results_table.md`.
- Bug caught locally before GPU time: Industrial has 48 first codes < beam 50
  (HF semantics: extra beams dead). Fixed.
- **Full MiniOneRec semantics, BF16: 27.9 ms median / 28.0 p95** (fused first level +
  Triton shared-prefix attention + compile), vs 56.5 ms prior BF16 stack, 869 ms HF. Full-test
  HR@10 0.15886 = FP32 reference exactly; NDCG@10 0.1249 vs 0.1247. Triton attention is ~2×
  closer to FP32 than the PyTorch BF16 attention path (self-check max err 0.06 vs 0.16).
- **Certified exact decoding, no forced suffix, BF16: 19.8 ms / 19.9 p95** (2 forwards:
  prompt+first-level tree, then 64 prefix rows). Top-10 certified globally optimal for 94%,
  top-20 for 86%. HR@1 0.0984 / HR@10 0.1624 / NDCG@10 0.1283.
- **HEADLINE: trie-renormalized scoring + certified exact decoding, BF16: 16.1 ms /
  16.25 p95.** Top-50 certified globally optimal for 99.9% of users (top-1..20: 100%). Quality
  above the FP32 MiniOneRec reference on every metric: HR@1 0.0984 (0.0941), HR@5 0.1408 (0.1404),
  HR@10 0.1646 (0.1589), NDCG@10 0.1289 (0.1247), HR@50 0.2390 (0.2361). 54× faster than HF
  generate (869 ms), 3.5× faster than the prior BF16 stack (56.5 ms), 7.1× faster than the
  prior FP32 exact stack (114.8 ms). Restricted (600-row SID) LM head: no 152k-row head at all.
- GemLite INT8 weight-only (uncompiled, torch attention): 37.1 ms vs BF16 41.3 — only
  10%; INT8 kernels at M≈50 are not bandwidth-efficient. Compiled variants pending.
- Paired bootstrap vs FP32 reference (4,866 users): fused+Triton beam (27.9 ms) ΔHR@10
  +0.00 [−0.10,+0.10] (equivalent); certified exact no-suffix (19.8 ms) ΔHR@1 +0.43 [+0.14,+0.72],
  ΔNDCG@10 +0.35 [+0.12,+0.59]; **certified exact trie (16.1 ms) ΔHR@1 +0.43 [+0.12,+0.76],
  ΔNDCG@10 +0.42 [+0.10,+0.74], ΔHR@10 +0.58 [−0.02,+1.15]**; GemLite INT8 ΔHR@10 −0.10
  [−0.29,+0.08] (equivalent).
- INT4 weight-only (GemLite A16W4, RTN g128): no speedup (beam 39.4 ms uncompiled vs 41.3 BF16;
  certified trie 16.5 / p95 19.6 ms vs 16.1 / 16.3 BF16) and lower fidelity (beam top-1 = FP32 for
  373/500 vs 471 BF16; certified trie NDCG@10 0.1274 vs 0.1289).
  INT8 (GemLite A16W8): quality-neutral, only 3–8% faster compiled. Negative result: at 50–200
  rows per forward these weight-only kernels do not beat cuBLAS BF16 on the A6000.
- Kernel profile of the compiled engines (eager replay of the same kernels): GEMMs ≈80% of GPU
  time for both the 27.9 ms beam and the certified-exact paths (≈75% of peak HBM bandwidth at
  M≈50–216); remaining glue ≈4 ms/request (from ≈14 ms before fusion); Triton beam attention
  ≈0.25–0.33 ms/request; prefill attention (masked SDPA) ≈0.35–0.5 ms. ⇒ at batch 1 the A6000
  BF16 path is within ~2× of the weight-streaming floor; further gains need better skinny-GEMM
  kernels, fewer bytes (FP8 on Ada), or fewer tokens in the first forward (template cache).
- **FP16 dominates BF16 at equal speed** (fused+Triton beam, full semantics): 27.5 vs 27.9 ms;
  vs FP32 reference: top-1 equal 500/500 vs 488; top-10 set equal 484/500 vs 374; rank positions
  equal 91.5% vs 57.7%; identical 50-lists 151 vs 0; max |Δscore| 0.15 vs 1.48. Requires Q
  pre-scaling (Qwen2's QKV biases overflow FP16 attention logits otherwise). Recommendation: serve
  LLM recommenders in FP16, not BF16, when list fidelity matters.
- Scoring rules, beam-50, BF16, full Office test: full-vocab (MiniOneRec) HR@10 0.1589 / NDCG@10
  0.1247; no-suffix 0.1624 / 0.1284; trie 0.1648 / 0.1287; **codebook (FlashRec-style per-level
  softmax) 0.1667 / 0.1299, HR@50 0.2470** — the restricted normalizations production engines use
  for speed are also *more accurate* than the objective the model was trained with.
- Exhaustive FP32 dump, shard 1 of 4 (1,217 users): under full-vocab scoring beam-50 recovers 86%
  of the exact top-10 (top-1 exact 99.8%) with identical HR@10; under codebook/trie scoring beam-50
  is essentially exact (99.6% / 99.9%). So beam's search error is real but not what limits quality.
- **Depth-discounted scoring** (in-sample on that shard, to be validated on MiniOneRec's validation
  split): score = lp(a) + w_b lp(b|a) + w_c lp(c|ab) + w_s (lp(\n)+lp(EOS)); w=(0.75, 0.3, 0.3)
  gives HR@10 0.1668 vs 0.1512 (+10% rel.), NDCG@10 0.1235 vs 0.1159; single λ on the tail
  (w_c=w_s=0.3) cross-fits to +1.15 pt [+0.25, +2.14]. Later SID levels should count less.
  Validation dumps (Office + Industrial, ~1.2k users each) queued for honest tuning.
- torchao INT8 + compile OOMed; skipped.
- **Paired ladder (ladderZ, one allocation, same A6000, 2×500 requests per rung):** FP32 105.0 →
  BF16 one graph 46.3 (separate-suffix variant 55.9) → +compile 37.5 → +fused first level +
  Triton 30.2 → certified exact no-suffix 21.6 → certified exact trie 17.8; beam-50 with trie
  scoring 17.7 (same cost: the certificate is free); exact trie M=32 17.9; prefix-filtered exact
  N=16 full semantics 21.2. This card is ~7–10% slower than earlier allocations of the same GPU
  type (e.g. 30.2 vs 27.9 ms for the same config), so ratios come from the paired ladder and
  absolute bests are reported with that spread.
- Inductor max-autotune (no cudagraphs): 27.7 vs 27.9 ms default — no gain at these shapes.
- FP16 certified exact no-suffix: 19.5 ms, HR@10 0.1619 (BF16 19.8, 0.1624).
- Mechanism (exhaustive FP32, 1,217 users): lp(c|ab) median −0.87/−2.46/−3.05/−3.38/−4.12 for
  1/2/3/4/6 siblings (≈ −log k structural penalty; r = −0.36); median 47% of mass leaks off the
  c-codebook even after a valid prefix; suffix is mixed (target rank up 28% / down 25% of users,
  r = 0.15 with log popularity).
- **FP32 certificate validation (certV) vs brute-force scoring of all SIDs:** trie scoring, 300
  users: 0 violations, top-10 certified 300/300, returned lists = exhaustive optimum at every
  K ≤ 20 (search recall@50 0.99993). No-suffix scoring, 200 users: 0 violations (190 certified at
  top-10), top-1 always optimal. Beam-50 with trie scoring (17.7 ms) gives the same quality as
  certified exact trie (HR@10 0.1650 vs 0.1646): under trie scoring beam is near-exact, and the
  exact decoder adds the proof at no cost.
- **Roofline (A6000, one full forward incl. full LM head + logsumexp, eager kernels in a CUDA
  graph):** BF16 8.1 ms at 1 token, 9.8 at 50, 11.0 at 88, 12.2 at 128, 16.1 at 256, 28.7 at 512,
  53.8 at 1,024 → 50 beam rows cost 1.2× one row; linear beyond ~256. INT8 weight-only (GemLite):
  5.2 ms at 1 token (1.55×), 8.3 at 50 (1.19×), no gain ≥ 88; INT4: 4.4 ms at 1 (1.8×), 8.7 at 50,
  slower ≥ 88. Our forwards carry 50–216 rows, which is why weight-only quantization barely helps.
- **Shared-template K/V cache (69 of 76–121 prompt tokens):** certified exact trie decoding
  **14.36 ms / 15.41 p95** (same quality: HR@10 0.1650, NDCG@10 0.1288, top-50 certified 99.9%);
  full-semantics beam 26.3 ms; exact no-suffix 18.2 ms. **869 → 14.4 ms = 60×.**
  Throughput, certified exact trie + template: 67.8 users/s (B=1), 135.6 (B=4), 145.9 (B=8)
  vs 77.9 users/s saturated for compiled beam-50.
- Exhaustive dumps, half the Office test set (2,433 users), paired bootstrap vs full/beam-50:
  tail weight λ=0.3 (lp(a)+lp(b|a)+0.3·rest) HR@10 0.1709 vs 0.1578 (**+1.31 pt [+0.66, +2.01]**),
  NDCG@10 0.1295 vs 0.1232; 2-fold cross-fit picks λ=0.3 in both folds. Beam-10 > beam-50 under the
  full objective (+0.82 [+0.08, +1.56]); exhaustive vs beam-50 under the full objective −0.12
  [−0.37, +0.12]. Search exactness is not the quality lever; the scoring rule is.
- **Throughput with template cache (A6000, BF16, users/s at B = 1/4/8/16/32):** certified exact
  trie 67.8 / 135.6 / 145.9 / 165.2 / **172.2**; beam-50 full semantics 37.5 / 69.2 / 77.0 / 86.0 /
  91.3. Exact decoding is ~1.9× ahead at every batch size (fewer tokens per user: prompt tail +
  88 trie nodes + 64 prefix rows vs prompt + 88 + 50 + 100 beam rows).
- **Depth-discounted scoring, honest evaluation:** weights tuned on 1,217 MiniOneRec *validation*
  users (grid, max NDCG@10, exhaustive search), evaluated once on 2,434 test users vs the FP32
  reference decode (full, beam-50): full-vocab with w_c=0.5, w_s=0.1 → HR@10 0.1684 vs 0.1578,
  **+1.07 pt [+0.41, +1.73]**, NDCG@10 +0.57 [+0.24, +0.91]; codebook with w_c=0.5 → +0.99
  [+0.21, +1.81] / +0.46 [+0.06, +0.85]; no-suffix full w_c=0.75 → +0.66 [+0.00, +1.27]; trie
  w_c=0.75 → +0.49 (n.s.). w_b=1 chosen everywhere: only the third code (and suffix) is discounted.
  Beam-50 and exact give the same numbers under tuned weights.
- FP16 + template cache: full-semantics beam **26.1 ms with top-1 = FP32 for 500/500** and HR@10
  0.1587 (FP32 0.1589) — the faithful fast path; certified exact trie 14.3 ms (= BF16 14.4);
  beam-50 trie 14.3 ms; exact no-suffix 18.2 ms.
- Whole-layer torch.compile incl. Triton attention: 14.29 vs 14.31 ms — no gain (GEMM-bound).
- **Office, full test (4,866), exhaustive FP32 simulation** (`research/results/sim_office_full.md`,
  `research/results/tune_office.md`): under the full objective exact search is slightly *worse* than
  beam-50 (NDCG@10 −0.08 [−0.14, −0.02]); beam-50 recovers 86.4% of the exact top-10. Codebook
  scoring untuned +0.90 [+0.35, +1.48] HR@10; validation-tuned codebook (w_c=0.5) **+1.15 [+0.55,
  +1.73] HR@10, +0.64 [+0.34, +0.96] NDCG@10**, matching the engine (0.1700 / 0.1309).
- **Engine, Office full test: certified exact, codebook, w_c=0.5, template, BF16 = 14.4 ms**; vs
  FP32 reference decode HR@1 +0.35 [+0.04, +0.68], HR@10 +1.11 [+0.53, +1.69], NDCG@10 +0.62
  [+0.32, +0.93], HR@50 +1.50 [+0.86, +2.16]; top-10 certified 99.7%, top-50 92.4%. FP16 same.
- **Industrial (4,533 users):** speed replicates (*measured on an L40S — this job ran on any GPU*:
  certified exact no-suffix 13.9 ms vs compiled beam 26.5 ms, fused beam 20.0 ms) but the scoring story does not transfer as-is: dropping the
  forced suffix *hurts* (NDCG@10 −0.42 [−0.59, −0.25]); trie ≈ full (+0.13 HR@10, n.s.). The
  scoring rule is dataset-dependent → must be chosen on validation (Industrial tuning pending).
- **Industrial certified exact trie: 11.5 ms on L40S** (48 first codes; no template cache) vs compiled
  beam 26.5 ms / fused beam 20.0 ms on the same L40S; top-20 certified 100%, top-50 97.9%; HR@10 0.1582 vs 0.1571 and
  NDCG@10 0.1167 vs 0.1172 for full-semantics beam (equal quality). The Office "narrow prefix
  filter helps" effect does not transfer (N=16 HR@10 0.1458, −1.1 pt). Robust claims: speed with
  equal-or-better quality via certified trie decoding on both datasets; scoring-rule gains beyond
  that are dataset-specific and must be tuned on validation.
- **Industrial, validation-tuned scoring (1,134 valid users → 3,400 test users):** no rule beats
  the original objective significantly (tuned codebook HR@10 +0.35 [−0.26, +0.97], NDCG@10 −0.03);
  untuned codebook/trie ≈ 0; dropping the suffix hurts (−0.56 [−1.03, −0.06] / −0.48 [−0.70, −0.27]).
  ⇒ The Office scoring gains (+1.1 pt HR@10) are dataset-specific. What generalizes: certified
  trie decoding at ~2× fewer forwards with equal quality on both datasets; and the recipe "choose
  the scoring rule on validation" (it picks codebook + w_c=0.5 on Office, ≈ original on Industrial).
- **Logit lens (1,000 users each):** SID codes are decided late. Office: top-1 first code agrees
  with layer 28 for ≤7% of users through layer 19, 45% at 22, 69% at 25; second code (given a)
  55% at 22, 71% at 25. Industrial: 21% at 16, 65% at 22, 77% at 25. Target's first code is in
  the lens top-10 for 44%/61% at layer 22 vs 51%/63% at the output (Office/Industrial).
  Implication: no early exit for the first two codes; depth reduction would need training.
- **Early exit for the c-level forward** (certified trie + template, Office): layers 28/22/18/14/10/6
  → 14.4/13.2/12.2/11.3/10.4/9.4 ms; HR@10 0.165/0.164/0.164/0.164/0.164/0.165 (flat) but HR@1
  0.098/0.091/0.083/0.073/0.066/0.062 and NDCG@10 0.129/0.124/0.121/0.116/0.113/0.111. The third
  code decides the order among siblings, not set membership; early exit is a latency/precision
  trade (−34% latency at −3.6 pt HR@1), not a free win. Certification is w.r.t. the truncated score.
- **Correction / A6000 Industrial numbers (indT):** the indH latencies above were on an L40S
  (job relaxed to any GPU). On the A6000: certified exact trie + template **14.0 ms / 14.4 p95**;
  certified exact codebook + template 14.1 ms (HR@10 0.1593, NDCG@10 0.1168, top-10 cert 94.7%);
  full-semantics beam FP16 + template 25.6 ms (HR@10 0.1584, NDCG@10 0.1179); FP32 graph 96.5 ms.
  ⇒ Industrial A6000: certified decoding 1.8× faster than the fully optimized full-semantics beam
  at equal quality; 11.5 ms vs 14.0 ms is the L40S vs A6000 difference.
- **Industrial, full test (4,533), exhaustive FP32** (`research/results/sim_industrial_full.md`,
  `research/results/tune_industrial.md`): beam-50 recovers 93.9% of the exact top-10 under the full
  objective (Office 86.4%); exact vs beam −0.02 pt HR@10 (n.s.). Validation-tuned codebook
  (w_c from the grid) +0.29 [−0.24, +0.84] HR@10, +0.02 NDCG@10 (n.s.); dropping the suffix
  −0.42 [−0.82, −0.02] / −0.46 [−0.65, −0.27]. Confirms: scoring gains are dataset-specific;
  certified decoding is quality-neutral on Industrial and quality-positive on Office.
- **L40S (Ada) results:** full-semantics fused beam BF16 20.1 ms (A6000 27.9); certified exact
  no-suffix 14.0 ms (A6000 19.8). **FP8 W8A8 (dynamic per-token, torch._scaled_mm rowwise) is
  slower**: beam 23.5 ms, exact 15.9 ms; quality ≈ BF16 (HR@10 0.1582 vs 0.1589; top-1 = FP32
  450/500). L40S roofline per forward at M = 1/50/128/256/512/1024: BF16 6.4/8.0/9.0/11.4/16.2/29.4 ms;
  FP8 6.7/8.3/11.6/17.6/28.9/51.9 (activation quantization + kernel overhead dominate); GemLite
  INT8 weight-only 4.3/6.3/7.3/10.5/17.0/30.9 (1.2–1.5× at M ≤ 128 — better than on the A6000).
  Negative result for naive FP8; a fused quant-in-RMSNorm FP8 path is future work.
- **Final paired ladder (ladder2: one allocation, same A6000, 2×500 requests per rung):** FP32
  100.8 → BF16 one graph 42.1 → +compile 35.0 → +fused first level + Triton 28.1 → +FP16 + template
  26.2 (top-1 = FP32 500/500) → **certified exact, trie 14.38 / 15.68 p95** → **certified exact,
  validation-tuned codebook (w_c=0.5) 14.37 / 15.64** (top-10 certified 99.7%; HR@10 0.1700 vs
  0.1589 FP32 reference). Throughput of the tuned decoder: 67.8 (B=1), 160.5 (B=8), 176.2 (B=32)
  users/s. **869 → 14.4 ms = 60.4× (HF FP32 → certified FP16); 56.5 → 14.4 = 3.9× over the prior
  BF16 stack; 114.8 → 14.4 = 8.0× over the prior FP32 exact stack.**

## Status log (2026-11-07/08, second session)

- **Can the second forward go? No, not for free** (`scripts/onepass.py`, exhaustive FP32 Office, 4,866 test
  users, validation-tuned codebook objective). Replacing the per-user third-code term by a user-independent
  per-item table fit on validation: HR@1 0.050 vs 0.098 (−4.8 pt [−5.5, −4.1]), NDCG@10 −2.9 pt. Item identity
  explains 77% of the variance of s(c|ab) overall but only 42% within each user's top-50; sibling order agrees
  72%. The third code carries user-specific ranking signal for the top slot.
- **Speculating the second forward's prefixes before the first forward does not work** (`scripts/speculate.py`,
  356 Office users present in both validation and test). To certify top-10 a predictor must cover every prefix
  with U2 > s_10. Best hit rate at 128 guessed prefixes: 29% (previous request's top prefixes + history
  prefixes); history alone 6%, popularity 4%. The previous request's top-10 overlaps the next one by 31%.
- **Certificate expansion sets are ~K under trie scoring** (`research/results/kscale.json`, both datasets). Prefixes
  with U2 > s_K, median / p90 / p99: Office trie K=10 10/12/14, K=100 104/111/117, K=500 489/510/524,
  K=1000 932/960/979; Industrial similar. Codebook (w_c=0.5) has a heavier tail (K=10 p99 35, K=500 p99 1,058).
  Under the full-vocabulary objective the bound is loose: K=10 p90 1,715 of 2,488 prefixes.
- **Single-child prefixes need no second forward under trie normalization** (s(c|ab)=0 exactly). Office: 581
  of 2,488 prefixes have ≥2 children (1,537 of 3,444 items). Multi-child prefixes needed, median/p90/p99:
  K=10 5/8/10, K=50 22/31/38, K=100 43/55/64, K=500 175/198/213 (Industrial K=500 205/238/259). One-forward
  certification is still rare (K=1: 44%, K=10: 0.5%). New engine `ExactTrieEngine` (`--engine exacttrie`)
  expands only multi-child prefixes; matches ExactEngine3 rank-for-rank and score-for-score on MPS FP32.
- **Large-K search error (exhaustive FP32 simulation, `research/results/beam_recall_largeK.json`).** Recall of the exact
  top-W by beam-W: full objective Office 44% (W=10), 49% (50), 53% (100), 64% (500); Industrial 62/67/69/79%.
  Trie objective: Office 84/95/96/99.6%; Industrial 87/95/97/99.9%.
- **The beam-search curse grows with list length** (`research/results/largeK_hr.json`, paired bootstrap vs the
  MiniOneRec decode = full objective, beam-W). Exact search under the full objective: Office HR@50 −1.8 pt
  [−2.5, −1.1], HR@100 −2.5, HR@200 −3.5, HR@500 −4.3 [−5.3, −3.2]; Industrial −0.1 to −0.7 (n.s.). Codebook
  w_c=0.5, exact: Office HR@100 +2.3 [+1.5, +3.0], HR@500 +2.4 [+1.4, +3.3]; Industrial HR@200 +0.9 [+0.1, +1.6],
  HR@500 +0.9 [+0.0, +1.8]. Trie: Office HR@500 +1.0, Industrial −1.6. Beam search's prefix-first pruning acts as
  an implicit depth discount; with an explicit discount, exactness stops hurting.
- **Validation-tuned trie family (`research/results/hybrid_rule.json`).** w_c chosen on validation = 0.75 for trie and
  for a codebook(a,b)+trie(c) hybrid. Office HR@10 vs reference: codebook +1.15, hybrid +0.92 [+0.33, +1.52],
  trie +0.76 [+0.16, +1.34]; Industrial all +0.29 (n.s.). The trie rules need 9/35/204 second-forward rows (p99)
  for K=10/50/500 vs 35/180/1,058 for codebook.
- **H100 (gpu-debug, one allocation, 2×500 requests per rung, Office):** FP32 graph 48.3 → BF16 graph 20.1 →
  +compile 12.9 → +fused first level + Triton 8.50 → +FP16 + template 8.48 (top-1 = FP32 500/500) → **certified
  exact trie 5.57 / 5.74 p95; validation-tuned codebook 5.66 / 5.76** (HR@10 0.1697). FP8 W8A8 6.01 ms (slower
  again, quality equal). Throughput, tuned codebook: 178 / 726 / 904 / 920 users/s at B = 1/8/32/64.
  Profile: 2,555 kernels and 5.9 ms GPU time per request; GEMMs ≈3.1 ms (≈50% of H100 HBM bandwidth), glue
  ≈2.8 ms (≈200 copy kernels for K/V cache writes, template concat, repeat_interleave, masked SDPA). On H100
  the engine is kernel-count-bound; the weight-streaming floor for two forwards is ≈1.6 ms.
- **Skinny GEMMs on the A6000 (`scripts/gemm_bench.py`):** per forward (28 layers, GEMMs only) cuBLAS 4.84 /
  5.78 / 6.58 / 7.19 ms at M = 16 / 64 / 140 / 216 rows; a tuned split-K Triton kernel only helps at M ≤ 64
  (5.28 ms at M=64, 9%). At M=140 the gate/up GEMM already runs at ≈57 TFLOPS: the A6000's first forward
  (prompt tail + 88 trie nodes) is compute-bound, so fewer rows, not better kernels, is the lever there.
- **Late entry for the third-code forward (`scripts/late_entry.py`, Office, 2,000 test users, codebook
  w_c=0.5, Quadro RTX 6000 FP16).** Prefix rows enter at layer e with an input built from the parent node's
  residual stream at layer e. Same-cost comparison at 6 remaining layers (e=22): full forward HR@1 0.140 /
  NDCG@10 0.175; ridge bridge (h_a, E[b], E[a] → h_b, fit on 600 held-out prompts, no labels) 0.132 / 0.169;
  early exit (first 6 layers) 0.086 / 0.145; parent state only 0.113 / 0.152 (adding E[b]−E[a] changes
  nothing). The bridge recovers most of what early exit loses but leaves −0.8 pt HR@1; its relative residual is
  ≈0.62 at every depth. A trade-off (F2 at 6/28 layers), not a free win.
- **Distilled late-entry bridge (`scripts/train_bridge.py`, `rapidtinyrec/speedrun/bridge.py`).** Bridge =
  ridge(h_a, E[b], E[a]) + MLP([rms(h_a), E[b], E[a]]) (2,048 hidden, output layer zero-initialized), trained
  for 3 epochs (≈30 s on an H100) on 3,000 Office *validation* prompts by KL between the full-depth and the
  late-entry third-code distributions (no item labels). Held-out KL 2.33 (ridge) → 0.088. Entry layer 22 (the
  second forward runs 6 of 28 layers), all 4,866 Office test users, codebook w_c=0.5, FP16, vs full depth:
  HR@1 0.0968 vs 0.0980 (−0.12 pt [−0.37, +0.12]), HR@10 0.1693 vs 0.1706 (−0.12 [−0.35, +0.08]), NDCG@10
  0.1304 vs 0.1312 (−0.08 [−0.22, +0.04]); top-1 identical for 91.7% of users, top-10 overlap 92.2%. Ridge only:
  −0.51 / −0.58 / −0.54 pt. Early exit at the same cost: −3.68 / −0.84 / −2.11 pt. Still above the MiniOneRec
  reference decode (HR@1 0.0941, HR@10 0.1589, NDCG@10 0.1247). **The third code does not need the lower 22
  layers.**
- **Large K, latency (batch 1, FP16, template, Triton, compiled; cohort of 500).** `ExactTrieEngine`
  (multi-child prefixes only): A6000 top-10 (M=16) 13.57 ms, top-50 (M=48) 14.08, top-100 (M=80) 14.70,
  top-200 (M=128) 15.06, top-500 (M=256) 17.95; certification 100% at every K on the cohort. H100: 5.46 /
  5.30 / 5.66 / 5.75 / 6.06 ms. Beam with trie scoring and the fused first level is the same two-forward
  structure without a proof (select W prefixes by U2, one c-forward): H100 beam-50/100/200/500 5.55 / 5.75 /
  6.26 / 7.25 ms.
- **Large K vs MiniOneRec semantics (full-vocabulary scoring, forced suffix, beam-W).** H100 batch 1:
  beam-100 9.90 ms, beam-500 18.12 ms vs certified top-100 5.66 / top-500 6.06 ms (3.0× at K=500, with a
  proof and +2.4 pt HR@500 for the tuned codebook rule on Office). A6000: beam-trie W=50/100/200 14.24 /
  15.10 / 17.00 ms vs certified top-50/100/200 14.08 / 14.70 / 15.06 ms.
  **Throughput at K=500 (H100, users/s):** certified top-500 173 / 374 / 414 / 450 (B = 1/4/8/16);
  beam-500 trie 132 / 229 / 253 (B = 1/4/8); MiniOneRec beam-500 54 / 68 / 71 → **6.4×**. K=100: certified
  185 / 689 / 858 (B = 1/8/32). Top-10 trie engine (M=16): 182 / 837 / 1,223 users/s (B = 1/8/32), vs 904 for
  the codebook three-stage engine at B=32.
- **Bridge depth frontier (Office, all test users, vs full-depth third code):** entry 22 (6 layers) ΔHR@1
  −0.12 [−0.37, +0.12], ΔNDCG@10 −0.08 (n.s.); entry 24 (4 layers) −0.27 [−0.58, +0.02] / −0.09 (n.s.);
  entry 26 (2 layers) −0.45 [−0.78, −0.10] / −0.24 [−0.43, −0.06]. Ridge-only and early exit are worse at
  every depth (early exit −3.3 to −3.7 pt HR@1).
- **Late entry in the engine (H100, one allocation, `runs/lateLH`):** certified exact, codebook w_c=0.5, M=64:
  5.57 ms → late entry at 22: **4.17 ms** (full-test HR@1 0.0968 / HR@10 0.1693 — identical to the offline
  bridge evaluation) → + whole-layer compile **3.84 ms**. Trie engine M=16: 5.03 ms without late entry.
- **Entry 18 (10 layers for the third code) is lossless:** ΔHR@1 +0.06 [−0.12, +0.27], ΔNDCG@10 −0.00
  [−0.12, +0.12].
- **Late entry for the first-level nodes is a trade-off** (`scripts/train_bridge_b.py`): the 88 a-node rows
  join forward 1 at layer 22 from bridge_b(h_22(last prompt token), E[a], E[last token]); s(a) stays exact.
  Held-out KL 2.16 → 0.139. Alone (exact third code): ΔHR@1 −0.21 [−0.55, +0.12], ΔHR@10 −0.27 [−0.74, +0.18],
  ΔNDCG@10 −0.25 [−0.51, −0.01]; only 61% of top-10 prefixes agree with full depth. Stacked with the c-bridge
  (trained on full-depth parent states): ΔHR@1 −1.79. The second code decides set membership and needs its
  lower layers more than the third code does.
- **Triton prompt attention for the fused first forward (`--tree-fast`, H100, `runs/fastH`):** trie engine
  M=16: 5.47 → **4.56 ms**, identical full-test quality (HR@10 0.1652); + late entry 22: **3.56 ms**
  (HR@1 0.0962, HR@10 0.1679); + whole-layer compile: **3.31 ms / 3.40 p95**. Late entry without the fast
  first forward: 4.16 ms (3.79 with compile-layer). Self-check of the prompt kernel vs FP32: max err ≤ 0.009.
- **A6000 MiniOneRec beam baselines:** full-semantics beam-100 30.6 ms, beam-500 83.2 ms (vs certified top-100
  14.7, top-500 17.95 ms: 2.1× / 4.6×); trie beam-500 25.95 ms.
- **Industrial bridges (validation-trained, all 4,533 test users, vs full depth HR@1 0.0847 / HR@10 0.1613 /
  NDCG@10 0.1181):** entry 22: ΔHR@1 −0.31 [−0.60, −0.02], ΔHR@10 −0.22 [−0.51, +0.07], ΔNDCG@10 −0.29
  [−0.44, −0.13]; entry 18: −0.35 [−0.62, −0.11] / −0.04 / −0.18 [−0.33, −0.04]; ridge −0.8 to −1.0; early
  exit −2.4. Office entry 14: −0.02 / +0.14 / +0.05 (lossless). Late entry is lossless on Office from 10
  layers and costs ≈0.2–0.35 pt on Industrial; retraining with prefix-weighted KL queued (`runs/bridgeW`).
- **FP32 brute-force validation of `ExactTrieEngine` (M=16, 300 cohort users, `runs/certT`):** 0 certificate
  violations; top-10 certified 300/300; top-1/5/10 equal to exhaustive scoring of all 3,444 SIDs for every
  user (search recall@20 0.9985, @50 0.919 — M=16 is sized for top-10/20).
- **One-pass trie engine (`OnePassTrieEngine`, every item scored in one forward, H100):** top-50 4.11 ms,
  top-500 4.37 ms; full-test quality identical to the two-pass certified decoder (HR@10 0.16790 both — the
  certified two-pass top-50 equals the exhaustive optimum). Two-pass with late entry is faster: top-10 3.37 ms,
  top-500 **3.81 ms** (H100, fast first forward + compile-layer, late entry 22).
- **A6000 late entry (`runs/lateLA`, paired):** codebook three-stage 14.33 → **9.68 ms** (HR@1 0.0968, HR@10
  0.1695); trie M=16 13.70 → **9.46 ms** (HR@10 0.1681). Triton prompt attention on the A6000: 13.65 → 13.26 ms
  (GEMM-bound GPU; small gain). Throughput with late entry: 101 / 235 / 256 users/s (B = 1/8/32).
- **H100 throughput, fast first forward + late entry + compile-layer:** 301 / 1,120 / 1,412 / **1,447** users/s
  (B = 1/8/32/64).
- **Better bridge training fixes Industrial:** prefix-weighted KL (half uniform over the 64 rows, half the
  softmax of their U2 bounds), 4,300 validation prompts, 6 epochs. Industrial entry 18: ΔHR@1 −0.07 [−0.22,
  +0.09], ΔHR@10 −0.04 [−0.24, +0.18], ΔNDCG@10 −0.04 [−0.13, +0.05] (was −0.35 / −0.04 / −0.18); top-1 = full
  for 91.6%. Late entry is lossless on both datasets with 10 layers.
- **Office bridge with prefix-weighted KL (4,600 validation prompts, 6 epochs), entry 22:** ΔHR@1 +0.27
  [+0.12, +0.45], ΔHR@10 −0.04 [−0.25, +0.16], ΔNDCG@10 +0.10 [−0.01, +0.20]; top-1 = full 94.4%; HR@10 0.1702.
- **H100 final kernel work (`runs/storeH`, paired):** FP16 bridge 3.24 ms (from 3.31 with the FP32 bridge);
  compiled K/V stores (`--fuse-store`) **3.16 ms / 3.23 p95**, identical quality (HR@10 0.16790); profile 1,475
  kernels, 3.47 ms GPU time per request.
- **A6000 (`runs/fastA`):** trie M=16 13.65 → Triton prompt attention 13.26 → + late entry 22 **9.06 ms**
  (HR@10 0.1677) → + compile-layer 9.07; late entry 18: 9.87 ms (HR@10 0.1685); codebook three-stage + fast +
  late 22: 9.31 ms (HR@10 0.1691).
- Graph-capture failures seen twice on the H100 with the FP32 bridge at batch > 1 (one-pass throughput at B=8;
  entry-18 quality pass) while other jobs shared the node and the inductor cache reported stale NFS handles;
  not reproduced with the FP16 bridge so far.
- **A6000 certified top-500 + fast first forward + late entry: 10.58 ms** (vs 17.95 ms without late entry; vs
  83.2 ms for MiniOneRec's beam-500 → 7.9×). A6000 throughput (trie M=16 + fast + late 22): 105 / 239 / 258
  users/s at B = 1/8/32.
- **Final paired runs, Office (`runs/finA` A6000, `runs/finH` H100; FP16, Triton prompt attention; H100 also
  compile-layer + fused stores; late entry = prefix-weighted bridge at layer 22; all 4,866 test users; Δ vs the
  FP32 MiniOneRec reference decode, paired bootstrap):**
  | decoder | A6000 ms | H100 ms | HR@1 | HR@10 | NDCG@10 | ΔHR@10 vs reference |
  |---|---:|---:|---:|---:|---:|---|
  | trie M=16, no late entry | 13.25 | 4.37 | — | 0.1652 | — | |
  | trie + late entry | 8.98 | 3.32 | 0.1007 | 0.1669 | 0.1307 | +0.80 [+0.23, +1.40] |
  | trie w_c=0.75 + late entry | 8.99 | 3.08 | 0.1005 | 0.1697 | 0.1320 | +1.07 [+0.47, +1.64] |
  | **codebook(a,b)+trie(c), w_c=0.75 + late entry** | **9.02** | **3.08** | 0.1009 | **0.1712** | **0.1327** | **+1.23 [+0.66, +1.81]** |
  | codebook w_c=0.5, three-stage M=64 + late entry | 9.17 | 3.10 | 0.1007 | 0.1702 | 0.1322 | +1.13 [+0.53, +1.71] |
  Headline: ΔHR@1 +0.68 [+0.33, +1.05], ΔNDCG@10 +0.79 [+0.48, +1.11], ΔHR@50 +1.05 [+0.39, +1.71]; top-10
  certified 100%. H100 latencies of configurations with the same work differ by up to ≈7% within one job.
- **A6000 throughput, final config (trie M=16 + fast + late 22, `runs/finA`):** 107 / 246 / 265 / 267 users/s
  (B = 1/8/32/64; B=32 capture failed once and passed on retry). H100 (`runs/finH`): 323 / 1,170 / 1,443 /
  **1,464** users/s.
- **First-level late entry, retrained with prefix-weighted KL (weights ½ uniform + ½ softmax(s(a)), 4,600
  validation prompts, 6 epochs; `runs/bridgeBW`):** the 88 first-code rows join forward 1 at layer **18**:
  ΔHR@1 +0.12 [−0.04, +0.31], ΔHR@10 +0.16 [−0.16, +0.49], ΔNDCG@10 +0.07 [−0.06, +0.21] (exact third code);
  top-10 prefix agreement 80.5% (was 61% with uniform KL at layer 22). Lossless. Using it end to end needs a
  third-code bridge trained on the late first-level states (cascade), in progress.
- **Industrial final (`runs/finA`, `runs/finH`; all 4,533 test users; paired vs our fastest FP16 engine for
  MiniOneRec's own beam-50 on the same GPU):** MiniOneRec beam 25.75 ms (A6000) / 8.37 ms (H100), HR@10 0.1582;
  certified trie M=16 12.89 / 4.23 ms, HR@10 0.1588 (+0.09 [−0.44, +0.62]); **+ late entry (layer 18, weighted
  bridge) 9.40 / 3.22 ms**, HR@10 0.1597 (+0.18 [−0.38, +0.71]), HR@1 −0.29 [−0.64, +0.07], NDCG@10 −0.08
  [−0.36, +0.20] — quality-neutral at 2.7× / 2.6× the speed. Late vs full depth (same engine): HR@1 −0.11
  [−0.29, +0.04], HR@10 +0.09, NDCG@10 −0.01.
- **Office certified top-500 + late entry (final config):** 10.09 ms A6000, 3.36 ms H100; top-500 certified 100%.
- First-level late entry at layer 22 (weighted): ΔHR@1 −0.12, ΔHR@10 −0.12, ΔNDCG@10 −0.12 (all n.s.), 71% top-10
  prefix agreement — layer 18 is better (81%). With the old third-code bridge stacked on late first-level
  states: ΔHR@1 −1.05 [−1.46, −0.68] → cascade-trained third-code bridge queued (`runs/bridgeCas`).
- **FP8 ceiling on the H100 (`runs/fp8H`, GEMM-only, 28 layers per forward):** FP16 1.18 / 1.24 / 1.58 / 1.58
  / 3.33 ms at M = 16 / 64 / 144 / 224 / 704; FP8 e4m3 with tensor-wise scales 0.65 / 0.71 / 0.90 / 0.97 /
  2.21 (1.5–1.8×); FP8 row-wise with BF16 output 1.64 / 1.56 / 1.72 / 1.62 / 2.85 (slower than FP16 at ≤224 rows —
  why the earlier per-token FP8 path lost). Static tensor-wise FP8 with SmoothQuant folding (smoothing factors
  folded into ln1, ln2, the v rows of wqkv and the up rows of wgu; `--fp8-smooth`) queued (`runs/fp8sH`).
- **Cascade late entry (`runs/bridgeCas`):** first-level rows enter forward 1 at layer 18 (weighted bridge_b),
  the third-code bridge is distilled on those late first-level states and K/V (target: the full-depth model's
  third-code distribution), prefix rows enter forward 2 at layer 22. Office, all test users, codebook w_c=0.5,
  vs full depth everywhere: **ΔHR@1 +0.14 [−0.08, +0.39], ΔHR@10 +0.00 [−0.37, +0.35], ΔNDCG@10 +0.04 [−0.13,
  +0.22]**; top-1 = full 82%, top-10 overlap 80%. Lossless. Forward 1 then runs layers 0–17 on the prompt tail
  only.
- **First-level late entry in the engine, H100 (`runs/nodeH`, paired, hybrid scoring, third code at 22):**
  latency 3.06 → 3.04 ms (H100 is kernel-bound; fewer rows don't matter at B=1); **throughput 1,170 → 1,634
  users/s at B=8 and 1,446 → 2,398 at B=32 (1.66×)**. B=64 failed: that code snapshot still had trainable bridge
  parameters (autograd graphs recorded during capture; 38.6 GB at B=32 vs 7.7 GB) — fixed; rerun in `runs/casH`.
- **Industrial first-level late entry at layer 18 (weighted, `runs/casInd`):** ΔHR@1 −0.02 [−0.18, +0.11],
  ΔHR@10 +0.18 [−0.09, +0.46], ΔNDCG@10 +0.01 [−0.11, +0.13]; top-10 prefix agreement 82.7%. Lossless on both
  datasets.
- **Cascade late entry in the engine, H100 (`runs/casH`, fixed code, paired):** hybrid scoring, third code at 22
  only: 3.02 ms → + first-level codes at 18 (cascade bridges): **2.90 ms / 2.98 p95**; full-test HR@1 0.0995,
  HR@10 **0.1712**, NDCG@10 0.1319; top-10 certified 100%. vs MiniOneRec FP32 decode: ΔHR@1 +0.53 [+0.16, +0.90],
  ΔHR@10 +1.23 [+0.66, +1.83], ΔNDCG@10 +0.72 [+0.40, +1.05]; vs the third-code-only late entry: ΔHR@10 +0.00
  [−0.33, +0.35]. Certified top-500 with both: 3.39 ms. FP16 baseline after the autograd fix (`runs/fp8sH` Q0):
  3.13 ms (was 3.19).
- **A6000 first-level late entry (`runs/nodeA`, paired, pre-fix code):** 7.87 → **7.14 ms** (−9%; forward 1 is
  compute-bound on the A6000). This allocation ran ≈13% faster than `runs/finA` for the same configuration.
- **Industrial cascade (`runs/casInd`):** first-level codes and third code both enter at layer 18; vs full depth
  everywhere: ΔHR@1 −0.13 [−0.33, +0.07], ΔHR@10 +0.13 [−0.15, +0.44], ΔNDCG@10 −0.02 [−0.16, +0.11]; top-10
  overlap 83.5%. Lossless on both datasets.
- **Throughput with both bridges (H100, `runs/casH` C4tp, fixed code):** 325 / 1,677 / 2,436 / **2,575**
  users/s at B = 1/8/32/64 (peak 7.2 GB at B=64), vs 1,484 users/s at B=64 with the third-code bridge only
  (`runs/nodeH`) → **1.73×**. A6000 without the first-level bridge (`runs/nodeA`): 120 / 253 / 274 / 276.
- **Industrial with both bridges in the engine (H100, `runs/casIH`, paired):** certified trie 4.24 ms → both
  bridges at layer 18: **3.07 ms**; HR@1 0.0841, HR@10 0.1602, NDCG@10 0.1171; top-10 certified 100%. vs
  MiniOneRec beam (8.37 ms, `runs/finH`): ΔHR@10 +0.22 [−0.38, +0.79], ΔNDCG@10 −0.06 [−0.35, +0.23], ΔHR@1 −0.22
  [−0.55, +0.11]; vs full-depth certified: ΔHR@10 +0.13 [−0.15, +0.42]. A6000 baseline (third-code bridge only,
  `runs/casA` C0): 8.96 ms.
- **A6000 throughput with the first-level bridge (`runs/nodeA` N1tp, pre-fix code):** 136 / 407 / 470 users/s at
  B = 1/8/32 vs 120 / 253 / 274 without → **1.72× at B=32**. B=64 ran out of memory on that snapshot (38 GB at
  B=32 from the autograd bug); fixed-code run in `runs/casA`.
- **A6000 with both bridges (`runs/casA`, fixed code, paired):** third-code bridge only 8.96 ms → both bridges
  **8.20 ms / 8.79 p95**; full-test HR@1 0.0993, HR@10 0.1712, NDCG@10 0.1318 (= H100). Industrial A6000 baseline
  (certified trie, no bridges, `runs/casIA`): 11.18 ms.
- **Throughput with both bridges, fixed code (users/s at B = 1/8/32/64; length-sorted batches, i.e. a best case):**
  Office A6000 (`runs/casA`) 119 / 398 / 465 / **483**; Industrial A6000 (`runs/casIA`) 129 / 461 / 563 / 596;
  Industrial H100 (`runs/casIH`) 309 / 1,783 / 2,858 / **3,068**; Office H100 (`runs/casH`) 325 / 1,677 / 2,436 /
  2,575. Industrial A6000 latency: 11.18 ms (no bridges) → 7.67 ms (both bridges), paired.
- **Static FP8 with SmoothQuant folding, H100 (`runs/fp8sH`, paired, hybrid scoring + third-code bridge +
  compile-layer):** FP16 3.13 ms → **FP8 2.65 ms / 2.83 p95** (−15%; weights 3.56 → 2.25 GB incl. FP16 embedding);
  calibration 64 held-out prompts, 1.8 s. Full-test quality pending.
- **Static FP8 quality: negative (`runs/fp8sH` Q1, α=0.5).** 2.65 ms, but full-test HR@1 0.0684 / HR@10 0.1473 /
  NDCG@10 0.1057: vs the same FP16 configuration ΔHR@1 −3.25 [−3.80, −2.71], ΔHR@10 −2.38 [−3.04, −1.75],
  ΔNDCG@10 −2.70 [−3.12, −2.29]; vs MiniOneRec's FP32 decode ΔHR@10 −1.15. Top-1 equal to FP16 for 37% of users.
  Per-tensor activation and weight scales are too coarse here (and the bridge sees shifted layer-22 states); the
  finer-grained row-wise FP8 kernels are slower than FP16 at these shapes. Not usable as built.

## Session 3 (night of 2026-11-08): literature sweep + new directions

Literature (five parallel sweeps, ~400 papers, digests in `research/lit2/`): positioning changes —
- **Certificate prior:** "Beyond the Beam" (arXiv 2609.33745, Sep 2026) states the same top-K certificate
  (K-th scored item vs bound of every unscored item; log-probs ≤ 0), but as post-hoc completion after a beam-40,
  full-vocabulary scores, ≤80 extra items, certifies top-20 for only 4.5–77.6% of queries. Older lineage:
  Stahlberg & Byrne 2019 / Stahlberg et al. 2022 (exact n-best NMT), PLT best-first search, Fagin's TA.
  → claim "first practical certified *decoder* (100% certified, 2 forwards, 2.9 ms on a 1.5B LLM)", not the
  certificate itself.
- **Trie normalization prior:** ZeroGR (2611.04715) renormalizes over valid children (for compute) and finds the
  ranking effect negligible on a small model; our +1.2 pt on an LLM and the bound-tightness argument are new.
- **Late entry priors:** GR4AD "LazyAR" (2602.22732) late-injects the previous SID at layer 6 of 9 in a *trained*
  0.16B model; FIRP/Hidden Transfer (2404.12022) predicts mid-layer states of future tokens for drafting; BRIDGE
  (2611.07425) per-level loop budgets. None: frozen backbone + same-depth parent-state bridge + certificate.
- Leaderboard (same protocol, Office HR@10): ours 0.1712 (no training) vs MiniOneRec paper 0.1634, S-GRec 0.1689,
  V-STAR 0.1746, SA-OPSD 0.1747, DASO 0.1834 (trained). Industrial: ours ≈0.160 vs SA-OPSD 0.1690.

Experiments:
- **In-flight expansion (one-forward certified decode): negative.** Choose prefix rows *inside* forward 1 at
  the third-code entry layer from a tuned-lens estimate of U2, certify with exact scores at the end
  (`InflightTrieEngine`, `scripts/inflight.py`, `runs/inflB`). Fraction of test users whose needed prefixes
  (U2 ≥ K-th score; mean 4.5, p99 10 at K=10) all fall in the lens top-M: ridge lens at layer 22 33% (M=16),
  55% (M=32), 78% (M=64); layer 24 57% / 81% / 94%; logit lens far worse. First-code pruning at layer 18 is
  worse (needed first codes mean 29). The fallback rate kills the one-forward gain.
- **Custom weight-streaming GEMM (Triton, FP16/INT8, fused norm/SwiGLU/residual epilogues): negative.**
  `rapidtinyrec/speedrun/wgemm.py`, `scripts/wgemm_bench.py`, H100, 28 distinct weight copies per graph (no L2
  reuse): cuBLAS wins at M ≥ 64 (qkv 6.1 vs 13.8 µs at M=144; gate-up 27 vs 50 µs); INT8 only wins at M=16
  (gate-up 15.1 vs 23.7 µs, down 10.5 vs 14.6). The fused-layer forward (`fused.py`, FP32 residual updated in
  place) is numerically sound (HR@10 0.1712 vs 0.1714; INT8 weights 0.1712, quality-neutral) but not faster.
  cuBLAS small GEMMs sit at ~5.4 µs regardless of bytes (launch-latency floor).
- **Value-augmented certified search** (`set_item_bonus`, `scripts/value_search.py`, `runs/valS`): exact top-K of
  model score + λ·v[i] with prefix bound U2 + λ·max v (still 2 forwards, 100% certified at M=32).
  Random "bids" (v ~ N(0,1)): LLM top-50 + rerank recovers 99.99% / 99.2% / 87.0% / **50.0%** of the exact
  top-10 at λ = 0.25 / 0.5 / 1 / 2. Popularity prior (λ=0.2, validation-tuned): test HR@10 0.1739 vs 0.1714,
  HR@50 0.2554 vs 0.2513 (rerank) — small.
- **Two-sided bounds under trie normalization** (`scripts/lbound.py`, `runs/lbndA`): best child ≥ U − w_c log n ⇒
  τ_L (K-th lower bound) and the expansion set E = {multi-child p : U(p) ≥ τ_L} are known after forward 1 and
  *guarantee* the certificate. Office (cascade bridges, cbtrie 0.75): |E| mean 0.75 / 3.5 / 6.7 (K = 1/5/10;
  p99 4 / 10 / 16, max 8 / 15 / 24) vs the minimal set |N| 0.60 / 2.3 / ≈4.5.
- **Collaborative fusion inside certified search (`scripts/sasrec.py`, `scripts/fuse_search.py`, `runs/fuseC`):**
  score = LLM score + β·log q_SASRec(i | history) (SASRec, 2 layers, d=64, trained on the train split in 58 s; alone: test HR@10 0.1500, NDCG@10 0.1156;
  per-user item term → prefix bound U2 + β·max over the prefix's items; still 2 forwards, M=32, 100%
  certified). β tuned on validation (0.5). **Office test (4,866): HR@10 0.1714 → 0.1825 (+1.11 [+0.62, +1.60]),
  NDCG@10 0.1319 → 0.1391 (+0.72 [+0.45, +1.00]), HR@50 0.2513 → 0.2721 (+2.08 [+1.44, +2.69]), HR@1 +0.33
  [−0.02, +0.70].** vs "LLM top-50 then rerank" at its own best β: HR@10 +0.25 [+0.08, +0.43], NDCG@10 +0.13
  [+0.04, +0.23], HR@50 +2.08 (rerank cannot reach items outside the LLM's top 50). Office leaderboard: 0.1825
  vs DASO 0.1834 (trained RL), SA-OPSD 0.1747, V-STAR 0.1746 — with no LLM training. vs MiniOneRec FP32
  decode (0.1589): +2.36 pt.
- **Dynamic per-token FP8 (W8A8, `--quant fp8`) is quality-neutral** (H100, `runs/tpfH` T1fp8): HR@10 0.1712,
  NDCG@10 0.1315 vs FP16 0.1712 / 0.1319 — unlike static tensor-wise FP8 (−2.4 pt).
- **Inductor PDL + combo kernels (H100, `runs/latH`):** 2.96 → 2.89 ms (−2.4%; same allocation).
- **Fused objective at large K (`runs/fuseK`, certified top-500, M=256, β=0.5; Office test):** HR@K for
  LLM / LLM-top-500-then-rerank / certified exact fused: K=50 0.2509 / 0.2723 / 0.2727; K=100 0.3005 / 0.3282 /
  0.3288; K=200 0.3697 / 0.4001 / **0.4071**; K=500 0.5037 / 0.5037 / **0.5434 (+4.0 pt)**; certified 100% at
  every K. A retrieval stage that returns hundreds of candidates gains most: rerank cannot change the set.
- **Joint (w_c, β) sweep (`runs/fuseJ`):** validation picks w_c=1.0, β=0.5 → test HR@10 0.1819 (+1.19 [+0.68,
  +1.69] vs LLM at its own best w_c), NDCG@10 0.1386; the first sweep's w_c=0.75 gives 0.1825. Robust to w_c.
- **Deeper cascade late entry (prefix-weighted, cascade on the layer-18 first-level states; `runs/bridgeC24`,
  `runs/bridgeC26`):** entry 24 (4 of 28 layers): ΔHR@1 −0.02 [−0.25, +0.21], ΔHR@10 0.00 [−0.37, +0.37],
  ΔNDCG@10 −0.04 [−0.21, +0.14]; **entry 26 (2 of 28 layers): ΔHR@1 0.00 [−0.25, +0.29], ΔHR@10 −0.04 [−0.41,
  +0.33], ΔNDCG@10 −0.04 [−0.22, +0.15] — lossless** (the old uniform-KL e26 bridge lost 0.45 pt HR@1).
  Forward 2 shrinks from 6 to 2 layer-passes.
- **Throughput with dynamic FP8 (H100, `runs/tpfH`):** FP16 2,515 / 2,528 users/s at B = 64 / 128 → FP8
  **2,920 / 3,065 (+16% / +21%)**, quality-neutral (above).
- **Latency levers (H100, `runs/latH`, same allocation, median of 2×500):** baseline 2.96 / 3.13 ms (start / end
  of job — ±5% drift); PDL + combo kernels 2.89; max-autotune 2.97; GemLite INT8 weight-only 3.43 (slower;
  HR@10 0.1710, neutral). Only PDL is (marginally) positive.
- **Model branch — trie-aligned SFT (`scripts/train_sft.py`, `runs/sftV1`):** 1 epoch on the train split
  (38.9k rows, lr 1e-5, AdamW, bf16 autocast, A40, 17.5 min), loss = per-level CE over the decoder's own
  restricted sets (codebook for a, b; valid children for c). Certified decoder (cbtrie 0.75, full depth):
  valid HR@10 0.2429 / NDCG@10 0.2003; **test HR@10 0.1767, NDCG@10 0.1345, HR@50 0.2643**. Paired vs the
  released checkpoint under the identical decoder (`runs/baseEV`, test 0.1677 / 0.1304 / 0.2446): **ΔHR@10
  +0.90 [+0.27, +1.54], ΔNDCG@10 +0.41 [+0.04, +0.78], ΔHR@50 +1.97 [+1.15, +2.77]**, ΔHR@1 +0.02 (n.s.);
  validation ΔHR@10 +1.27 [+0.68, +1.85]. Full-vocabulary CE control (same data/steps, `runs/sftV2`) pending —
  needed before attributing the gain to the aligned loss.
- **Industrial fusion (`runs/fuseI`, SASRec valid-tuned β=0.5, both cascade bridges at 18):** HR@10 0.1617 →
  0.1668 (+0.51 [+0.07, +0.95]), NDCG@10 0.1177 → 0.1220 (+0.42 [+0.19, +0.66]), HR@50 +0.84 [+0.22, +1.48];
  vs rerank50 HR@10 +0.18 [+0.02, +0.33]. Smaller than Office (SASRec weaker relative to the LLM there).
- **Fusion in the CUDA graph (H100, `runs/fusH` B16, M=16):** 3.03 ms / 3.30 p95 (≈+0.1 ms for the per-request
  bonus tables), HR@10 0.1827, NDCG@10 0.1391, top-10 certified 100% at M=16.
- **Entry 24 on the H100 (`runs/e24H`, PDL+combo, same allocation):** third code at 22: 2.90 ms → at 24:
  **2.77 ms**; HR@10 0.1695 / NDCG@10 0.1304 (vs 0.1712 / 0.1319 at 22 in `runs/casH`; bridge eval: lossless).
- **Entry 26 on the H100 (`runs/e26H`, PDL+combo, gpu2802 — same node as `runs/e24H` E22 2.90 ms): 2.64 ms /
  2.74 p95** (forward 2 = top 2 layers). Paired, all 4,866 users, vs the *full-depth* model under the same
  decoder (`runs/baseEV`): ΔHR@10 +0.12 [−0.27, +0.51], ΔNDCG@10 0.00 [−0.20, +0.20], ΔHR@1 −0.12 [−0.39,
  +0.14] — lossless. vs the entry-22 cascade (which sits +0.35 [−0.02, +0.74] above full depth): ΔHR@10 −0.23
  [−0.41, −0.04], ΔNDCG@10 −0.15 [−0.27, −0.05]. Entry 24: 2.77 ms; vs entry 22 ΔHR@10 −0.16 [−0.35, 0.00].
- **Industrial entry 26 is NOT lossless (`runs/bridgeI26`, cascade on layer-18 first-level states):** ΔHR@1
  −0.46 [−0.79, −0.15], ΔHR@10 −0.18 [−0.51, +0.13], ΔNDCG@10 −0.32 [−0.51, −0.14] vs full depth. Industrial
  keeps entry 18 (lossless). Two-layer entry is dataset-dependent.
- **Throughput, entry 26 (H100, `runs/e26H`):** FP16 2,617 / 2,632 users/s (B = 64 / 128) vs 2,515 / 2,528 at
  entry 22; **FP8 dynamic + entry 26: 3,040 / 3,171 users/s** (best). Fusion in the graph costs little in
  throughput (`runs/fusH`, entry 22, FP16): 307 / 1,550 / 2,443 users/s at B = 1 / 8 / 64 (vs 2,515 at B=64).
  E26 + fusion latency rerun showed a p95 outlier tail (12 ms; median 2.98) — recheck.
- **Fine-tuned model + fusion (`runs/fuseS1`, full depth, valid-tuned β=0.3, w_c=0.75):** test **HR@10 0.1852**,
  NDCG@10 0.1388, HR@50 0.2797; vs the fine-tuned model alone +0.84 [+0.41, +1.29] HR@10, +0.42 [+0.19, +0.66]
  NDCG@10. Best Office number of the project (DASO 0.1834). vs the released checkpoint under the same decoder
  (0.1677): +1.75.
- **Original bridges on the fine-tuned model (`runs/sftBr`):** entry 22 HR@10 0.1743 / NDCG@10 0.1315, entry 26
  0.1714 / 0.1294 (vs 0.1767 / 0.1345 full depth) → bridges should be retrained for a fine-tuned backbone.
- **Model branch control — the aligned loss is NOT what helps (`runs/sftV2`, full-vocabulary CE, same data,
  steps, lr):** test HR@10 0.1753 / NDCG@10 0.1337 / HR@50 0.2643 (vs released +0.76 [+0.12, +1.40] / +0.33
  [−0.03, +0.70] / +1.97 [+1.15, +2.71]). Aligned vs control: ΔHR@10 +0.14 [−0.16, +0.47], ΔNDCG@10 +0.08
  [−0.07, +0.24], ΔHR@50 0.00; validation ΔHR@10 −0.14 [−0.43, +0.14]. **Conclusion: one more SFT epoch on the
  train split helps the released checkpoint (+0.8–0.9 HR@10, +2.0 HR@50); aligning the loss with the
  decoder's restricted normalization adds nothing measurable.** Negative for the "align training with
  decoding" hypothesis (agents flagged it as an open gap). Pure-trie loss variant cancelled.
- **Latency tail with the fusion term on gpu2802 (`runs/e26fH`):** 27% of requests at 12–17 ms in every length
  bucket, only with the per-request bonus copy and only on that node (`runs/fusH` on gpu2801: p95 3.30) →
  pageable host-to-device copy inside the timer. Fixed: bonus rows staged in pinned memory outside the timer
  (as prompts are). Re-measured in `runs/finalH`.
- **Filtered retrieval (`scripts/filter_search.py`, `runs/filtS`, Office, 2,000 users, filter = item term 0/−∞,
  certified at M=32 for 100% of users under every filter):** recall of the exact filtered top-10 by
  "LLM certified top-50, then filter" / "top-500, then filter": 50% eligible 99.6 / 99.6%; 20% 92.8 / 99.7%;
  **5% eligible 30.5% / 99.7%** (3.05 items survive in the top 50); category filter 25% of first codes 88.3 /
  99.7%; 10% of first codes 68.0 / 99.8%. HR@10 at 5% eligibility: exact 0.029 vs top-50-then-filter 0.018.
  Two forwards regardless of selectivity; filter-after-retrieval needs ~10× the candidate list to match.
- **Bridges retrained for the fine-tuned backbone (`runs/sftB1`, ~2 min each):** third code at 22 ΔHR@10 0.00
  [−0.18, +0.18], first-level at 18 ΔHR@10 0.00 [−0.33, +0.37] vs that model's full depth — the recipe
  transfers; cascade third-code bridges (22, 26) training (`runs/sftB2_*`).
- **Final paired H100 ladder (`runs/finalH`, one allocation, Office, batch 1, median of 2×500):** MiniOneRec
  beam-50 semantics in our FP16 engine 8.43 ms → certified exact (trie M=16, cbtrie 0.75, PDL) 4.35 → + both
  bridges (third code 22) 2.93 → third code 26 **2.75 ms**.
- **Final paired H100 ladder, continued (`runs/finalH`):** + SASRec term in the graph (entry 26, pinned staging):
  **2.72 ms / 2.97 p95, HR@10 0.1829, NDCG@10 0.1390, top-10 certified 100%** (tail fixed); certified top-500
  with fusion + entry 26: **2.92 ms** (top-500 certified 100%; MiniOneRec beam-500 18.1 ms in `runs/largeKH`);
  FP8 dynamic + entry 26 + fusion: 3,006 / 3,155 users/s (B = 64 / 128), HR@10 0.1819, NDCG@10 0.1382.
- **Industrial deeper entry (cascade, `runs/bridgeI22`, `bridgeI24`):** entry 22 ΔHR@1 −0.29 [−0.55, −0.04],
  ΔHR@10 0.00, ΔNDCG@10 −0.12 [−0.27, +0.03]; entry 24 ΔHR@1 −0.51 [−0.82, −0.22], ΔNDCG@10 −0.32. Deepest
  lossless entry on Industrial stays 18.
- **Industrial extra SFT epoch (`runs/sftI`, aligned loss):** test ΔHR@10 +0.49 [−0.15, +1.13], ΔNDCG@10 +0.01,
  **ΔHR@50 +1.81 [+0.95, +2.65]**; validation ΔHR@10 −0.35 [−0.97, +0.24], ΔHR@50 +1.19 [+0.31, +2.05]. One more
  epoch helps deep recall on both datasets; top-10 only on Office.
- **Cascade bridges for the fine-tuned backbone (`runs/sftB2_22`, `sftB2_26`):** third code at 22: ΔHR@1 −0.29
  [−0.58, 0.00], ΔHR@10 −0.02 [−0.35, +0.35], ΔNDCG@10 −0.15 [−0.33, +0.02] (≈lossless); at 26: ΔHR@1 −0.60
  [−0.92, −0.27], ΔNDCG@10 −0.27 [−0.47, −0.07] (not lossless). The deepest lossless entry depends on the
  backbone (released Office: 26; fine-tuned Office: 22; Industrial: 18) — pick it on validation per model.
- **Seed bug:** `train_sft.py --seed` had no effect (MiniOneRec's dataset class reseeds `random` with 42 inside
  `data.prompts()`), so the "seed 1" run reproduced seed 0 bit-for-bit. Consequence: aligned and control runs
  saw the identical data order (a cleaner control). Fixed (own `random.Random(seed)`); seed-1 reruns of both
  losses queued (`runs/sftS1`, `runs/sftS2`).
- **Fine-tuned full stack (`runs/sftFull`: extra SFT epoch + its own bridges (first level 18, cascade third code
  22) + SASRec β=0.3, M=16):** Office test HR@10 **0.1854**, NDCG@10 0.1387, HR@50 0.2758 (top-10 certified
  99.86%). vs released full depth: ΔHR@10 +1.77 [+1.07, +2.45], ΔNDCG@10 +0.83 [+0.44, +1.20], ΔHR@50 +3.12
  [+2.28, +3.97]; vs released + bridges + fusion (`runs/fusH` B16, 0.1827): ΔHR@10 +0.27 [−0.31, +0.84] (n.s.) —
  fusion carries most of the gain; the extra epoch adds little on top.
- **Industrial final (H100, `runs/finalIH`, one allocation):** MiniOneRec beam-50 semantics 8.37 ms (HR@10
  0.1582); certified trie M=16 4.08 ms; + both bridges (18/18) **3.11 ms** (HR@10 0.1619, NDCG@10 0.1178); +
  SASRec term 3.45 ms (HR@10 **0.1670**, NDCG@10 0.1220); FP8 + bridges + fusion throughput **3,542 / 3,738
  users/s** (B = 64 / 128), HR@10 0.1661, NDCG@10 0.1215.
- **A6000 final (`runs/finalA`, Office):** beam-50 semantics 22.4 ms; certified trie 11.4 ms; + both bridges
  (first level 18, third code 26) **6.38 ms**; + SASRec term 6.44 ms (HR@10 0.1825, NDCG@10 0.1388); throughput
  with fusion 485 / 502 users/s (B = 32 / 64). (HF `generate` FP32: 868.8 ms → 135× at batch 1.)
- **Seed-1 rerun (fixed RNG, `runs/sftS1`):** aligned-loss fine-tune vs released: ΔHR@10 +0.86 [+0.21, +1.54],
  ΔHR@50 +1.93 [+1.11, +2.71] (seed 0: +0.90 / +1.97); seed 1 vs seed 0: ΔHR@10 −0.04 [−0.55, +0.47]. Robust.
- **Industrial fused objective at large K (`runs/fuseKI`, β=0.5, bridges 18/18):** HR@K LLM / top-500-then-rerank
  / certified exact fused: K=200 0.3799 / 0.3993 / **0.4017**; K=500 0.5231 / 0.5231 / **0.5438 (+2.1)**;
  top-10…200 certified 100%, **top-500 only 85.2% at M=256** (Industrial needs a larger expansion budget for
  K=500 under the fused objective; the uncertified lists are still the best found among 256 prefixes).
- **Seed-1 control (`runs/sftS2`, full-vocabulary CE):** aligned vs control (seed 1) ΔHR@10 +0.06 [−0.21, +0.35]
  test, −0.18 [−0.49, +0.12] validation. The aligned-loss negative replicates across seeds.

### Session 3 summary (end of night, 2026-11-08 ~08:15 UTC)
New, kept: exact objective fusion (Office HR@10 0.1825 at 2.72 ms H100; Industrial 0.1670 at 3.45 ms;
HR@500 +4.0 / +2.1); filters exact (5% eligibility: top-50-then-filter recovers 30%); two-sided trie bounds
(guaranteed expansion set ≈0.7–1.1 K); third code at layer 26 on Office (2.75 ms, lossless vs full depth);
dynamic FP8 throughput (3,155 / 3,738 users/s). Model branch: an extra SFT epoch +0.8–0.9 HR@10 on Office
(2 seeds), +1.8–2.0 HR@50 on both datasets; full stack 0.1854. Negatives: in-flight one-forward expansion,
custom Triton GEMMs, GemLite INT8, max-autotune, aligned training loss, layer-26 entry on Industrial and on
the fine-tuned backbone. All commits local on `speedrun/overnight-20261107` (not pushed).

## Session 4 (2026-11-09)
Oscar refused key auth from an off-campus network (no Brown VPN), so this session started with local work.
- **SASRec inside the graph (`collab.py`, `bench.py --collab`):** SASRec inference rewritten as plain tensor ops
  (CPU check vs the training module: logits within 1.4e-5, clamped log q within 2.1e-5). The engine forks a side
  stream at the start of `run()` and joins before the bound is used (after forward 1), so the per-request input
  is the 20-item history and the latency includes SASRec. Queued: `collab_job.sh` (file vs graph, top-500 at
  M = 256 / 512, FP8 throughput) on both datasets.
- **Diversity caps (negative, `research/results/diversity_office.json`):** exact top-10 with ≤ 1–3 items per first code
  or per (a, b), from certified top-500 lists (500-user cohort, LLM-only and fused): top-50-then-diversify recovers
  99.7–100% of the exact capped top-10 and returns 10 items for ≥ 99.4% of users, because a top-50 list already
  spans ~24–25 first codes. Diversity caps are not where exact search matters on these catalogs.
- **Catalog scaling (queued, `scale_catalog.py`):** synthetic denser catalogs on the real model (the vocabulary can
  address 88 × 256 × 256 = 5.8M SIDs): `siblings` adds third codes under the 2,488 real prefixes (up to 300k),
  `prefixes` adds new (b, c) under real first codes (up to 1M). Measures certification at M, the guaranteed and
  minimal expansion sets, and latency (`bench.py --catalog`).
- **Other backbones (planned):** public MiniOneRec-format SFT checkpoints of Qwen2.5-3B and 7B (HF
  `acdxuan/minionerec`; same 600 SID tokens and ids as the release, so same catalog and test split) and an
  Industrial SFT + GDPO (RL) pair (`onesfour/MiniOneRec-1.5B-SFT-GDPO`, own SID index). `models_job.sh` runs
  beam-50 vs certified, retrains bridges (entries scaled by depth), and adds fusion. OpenOneRec (Qwen3, 8,192-way
  codebooks) would be the real cross-family test, but its RecIF data is gated on Hugging Face.
- **Results (Oscar via a shared off-campus SSH connection, 2026-11-09):**
  - *SASRec in the graph (`runs/collabO`, `collabI`, H100):* Office 2.89 ms / p95 2.97 end to end vs 2.66 ms with
    precomputed rows (same allocation; repeated in `runs/collabO2`: 2.66 / 2.89); Industrial 3.09 vs 3.07 ms (the side
    stream hides SASRec there). Quality identical (paired ΔHR@10 0.00 both; same top-10 set for 99.0% / 99.6% of
    users, rest FP16 near-ties vs half-precision stored rows). FP8 throughput with SASRec in the graph: Office 3,048 /
    3,134, Industrial 3,581 / 3,660 users/s at B = 64 / 128. Trimming SASRec's last layer to the last position changed
    nothing (launch-bound); a `torch.compile`d head was faster (top-500 2.87 vs 3.08 ms) but returned wrong values
    inside the graph (top-500 HR@1 0.034 vs 0.062) — not used.
  - *Fused top-500:* Office 3.08 ms (M = 256, 100%), 3.28 ms (M = 512); Industrial 3.50 ms at M = 256 (83.2%
    certified) → **4.23 ms at M = 512, 100% certified**.
  - *Catalog scaling (`runs/scaleA`, `scaleP`, A6000; `research/results/scale_catalog_office.json`):* minimal expansion
    |N| flat at ≈ 8.4 / 42 / 410 (K = 10 / 50 / 500) from 10k to 1M SIDs (real: 4.7 / 22 / 167 thanks to 1,907
    single-child prefixes); guaranteed |E| grows with branching (K = 10: 7 → 290–537). Certified top-10 ≥ 99.6% at
    M = 16 and 100% at M = 32 at every size; top-50 ≥ 98.2% at M = 64, 100% at M = 128; top-500 needs M ≥ 512 on
    dense catalogs. Same-allocation latency (M = 16): real 6.33 / 6.32 ms, 1M SIDs 6.36 ms (M = 32: 6.36 ms).
  - Report v10 published (same URL).
- **SFT vs RL (GDPO) pair (`runs/gdpoP`, H100, HF onesfour/MiniOneRec-1.5B-SFT-GDPO, Industrial with its own
  RQ-VAE index; 19% of items carry a 4th collision code → merged into 268 3-code groups, `SPEEDRUN_SID_LEVELS=3`;
  trie objective, no forced suffix; full depth, no bridges):** beam-50 5.81 / 5.81 ms vs certified exact 4.67 / 5.02 ms
  (SFT / GDPO), top-10 certified 100% for both; beam vs exact ΔHR@10 +0.02 [−0.04, +0.09] (SFT) and −0.02
  [−0.07, 0.00] (GDPO), same top-10 set for 95–96% of users (overlap 99.5%) — negligible search error under trie
  scoring. RL sharpens the distribution: top-50 certified at M = 16 for 26–31% of users vs 14–20% (SFT). Under this
  evaluation GDPO is −1.96 [−2.71, −1.19] HR@10 vs its SFT parent (cbtrie); GDPO was trained against full-vocabulary
  4-code beam rewards, so this is decoding-objective mismatch, not a verdict on RL.
- **Other backbones, same SID index and test set (HF acdxuan/minionerec, community SFT with MiniOneRec's script;
  weaker than the release: beam-50 HR@10 0.1488 (3B), 0.1443 (7B) vs 0.1587 (1.5B)). Kernels generalized to any
  KV-head count (7B: 28 / 4).**
  - *3B (36 layers, `runs/m3B_A`, `m3B_B`, H100):* beam-50 13.01 ms → certified full depth 6.91 ms (ΔHR@10 +0.12
    [−0.18, +0.43] vs beam; top-10 certified 100%) → third-code bridge at 28 of 36 **4.70 ms** (ΔHR@10 −0.06 [−0.31,
    +0.18] vs full depth) → + SASRec in the graph 5.03 ms, **HR@10 0.1716 (+2.22 [+1.64, +2.79]), NDCG@10 +2.06,
    HR@50 +3.49** (β = 0.5 from the 1.5B, not retuned); FP8 + fusion 955 users/s (B = 32/64), HR@10 0.1702. First-level
    bridge at 23 of 36 (3 epochs) is not lossless (ΔHR@10 −0.37 [−0.74, −0.02]; cascade −0.45) and saves only 0.16 ms.
  - *7B (28 layers, `runs/m7B_A`):* beam-50 21.07 ms → certified full depth 11.74 ms (ΔHR@10 +0.04 [−0.25, +0.33];
    top-10 certified 99.96%). Bridges: third code at 22 −0.10 [−0.31, +0.10]; first level at 18 −0.18 [−0.49, +0.08];
    cascade −0.25 [−0.55, +0.04] (NDCG −0.07) — ≈ lossless as on the 1.5B.
  - *7B timed (`runs/m7B_B`):* third code at 22 **7.78 ms** (ΔHR@10 −0.02 [−0.18, +0.14] vs full depth), both bridges
    7.56 ms (−0.25 [−0.60, +0.08]); + SASRec in the graph 8.00 ms, **HR@10 0.1683 (+2.38 [+1.81, +2.96]), HR@50 +3.43**;
    FP8 + fusion 467 / 459 users/s (B = 32 / 64), HR@10 0.1679; beam-50 re-timed 21.05 ms.
- **Industrial catalog scaling (`runs/scaleI`, A40):** |N| ≈ 7.8 / 38 / 350 (K = 10 / 50 / 500) from 10k to 1M SIDs
  (real 5.2 / 25 / 186); top-10 certified ≥ 98.6% at M = 16, 100% at M = 32; top-50 100% at M = 128; latency M = 16
  real 9.24 / 9.24 ms, 1M 9.32 ms (M = 32: 9.28 ms).

## Session 5 (2026-11-10): same-GPU comparison against an industry engine

- **NVIDIA SID-GR cannot be reproduced from public code.** `NVIDIA/recsys-examples/examples/sid-gr-inference` imports
  its decode attention (`gr-decode_atten`, CuTe DSL) from `third_party/gr-decode-attention`, a submodule pointing at
  `../gr-decode-attention.git`; neither `NVIDIA/gr-decode-attention` nor the fork named in its README
  (`cb521/...`) is public (HTTP 404, checked 2026-11-10), and the in-repo choices are `--decode-backend fake|real`.
  The "real" backend, which carries its headline numbers (17.6 ms batch 1, ctx 1000, beam 256), is therefore not
  runnable by outside parties. Its model code is also Qwen3-only.
- **FlashRec instead** (`sohu-mptc/FlashRec` 0.1.2 @ 1089682, Apache-2.0): fully public (CUDA-graph wide beam incl.
  expansion, fused CUDA trie kernel, restricted per-codebook LM head, radix prefix cache, cross-request decode waves,
  FP8 W8A8 + FP8 KV). Qwen3-only, so `scripts/flashrec_qwen2.py` adds Qwen2 (QKV bias into the fused qkv_proj, no
  QK-norm, `HAS_NORM` constexpr in its fused Triton QK-norm/RoPE/FP8-KV kernel) — 3 files, ~60 lines.
- Harness: `scripts/export_workload.py` (our exact prompt token ids, targets, cohort, shared prefix, SID layout as
  level-grouped token ids, catalog as token triples), `scripts/flashrec_bench.py` (FlashRec's offline API in its own
  venv; template pinned in its radix cache, other prefixes evicted before every timed request),
  `scripts/flashrec_setup.sh`, `scripts/flashrec_job.sh smoke|latency|throughput`.
- FlashRec's objective = beam search over a per-level codebook log-softmax, no suffix = our
  `--norm codebook --suffix none` beam-50 (agreement reference, same allocation).
- **Results (H100, one allocation each; `runs/frLat`, `runs/frTp`, `runs/frCand`):**
  - Batch-1 latency (FlashRec: `engine.generate()` wall; ours: graph replay, + D2H): FlashRec BF16 11.48 / FP16 11.71
    (11.80 re-run) / FP8 14.22 ms; ours beam-50 under FlashRec's objective 5.15 (5.19), beam-50 MiniOneRec 8.36,
    certified 18/26 2.57 (2.59), + SASRec in graph 2.83 (2.85) ms. FlashRec GPU-kernel time 6.78 ms / request
    (1,878 kernels, profiler) > our end-to-end. Decode graphs captured (19 sizes); trie JIT loaded.
  - Throughput (users/s, B = 16/32/64/128): FlashRec FP16 408/431/428/500, FP8 433/370/363/489; ours beam-50
    457/478/489, certified FP16 2,310/2,559/2,678/2,681, FP8 2,391/2,896/3,077/3,148.
  - Quality (all users): FlashRec FP16 = BF16 HR@10 0.1644, FP8 0.1554 (−0.90 [−1.32, −0.47]); ours beam-50 under its
    objective 0.1679 (+0.35 [+0.04, +0.64] vs FlashRec FP16). Fused certified vs that exact objective +1.46
    [+0.88, +2.01] HR@10, +2.57 HR@50; certified 18/26 vs it +0.10 (n.s.).
  - Agreement with exact beam under the same objective (500-user cohort): top-1 80%, top-10 overlap 81%.
- **FlashRec numerical drift (diagnosed, not resolved):** its `beam_score` = cum / length (length_penalty 1);
  first-code log-probs differ from HF FP32 by 0.23 nats mean (HF FP16 0.002, BF16 0.02: `runs/precChk`). Unchanged
  with radix / graph / fused expand / per-codebook head off (`runs/frDiag`), with a 12-KV-head copy of the
  checkpoint (`runs/frMHA`, rules out GQA-6), with contiguous Q/K before RoPE (`runs/frDiag3`), lm_head == embed
  exactly; widening its 2×beam candidate cut to 256 changes nothing (bit-identical quality). Patch verified
  (bias loaded, no QK-norm). Paper uses our exact implementation of its objective as its quality.

## Session 6 (2026-11-15): answering the first external review

A reviewer (a friend of the author, on the ACM draft) raised four points; all four hold.
1. *The headline speedup mixes changes* (scoring rule, bridges, suffix forwards, engine). Planned: a same-engine,
   same-objective, same-precision comparison in one allocation: beam-50 vs certified (full depth) vs + third-code
   bridge vs + both bridges, under cbtrie and under FlashRec's codebook objective (`scripts/review_job.sh ctlA/ctlB`).
   Table 2 mixed bridge configurations (0.1714 = bridges 18/22, 0.1689 = 18/26); now one configuration (18/26)
   throughout, where fusion adds +1.36 HR@10 [+0.82, +1.85] (was reported as +1.11 against the 18/22 baseline).
2. *"Without loss" overstated.* Measured from existing lists (all 4,866 Office users, vs full-depth cbtrie M=16):

   | bridges | HR@10 | top-1 agrees | top-10 overlap |
   |---|---:|---:|---:|
   | third code only, entry 22 (`bridge_e22_w`) | 0.1712 | 95.6% | 94.0% |
   | first level 18 + third 22 (cascade) | 0.1712 | 81.6% | 78.6% |
   | first level 18 + third 24 | 0.1695 | 81.1% | 77.9% |
   | first level 18 + third 26 (deployed) | 0.1689 | 79.8% | 77.1% |

   Aggregate quality is unchanged, but the **first-level bridge** makes the bridged model a different ranker; the
   third-code bridge alone is nearly faithful. The first-level bridge's held-out KL was still falling at epoch 6 on
   4,600 validation prompts (0.038), so we retrain it label-free on 38k train-split prompts
   (`scripts/bridge_data_job.sh`). The exhaustive check behind "0 violations" covered the full-depth decoder only;
   `review_job.sh ver1-3` verifies the bridged decoder against its own objective scored for every item (same engine
   with all 581 multi-child prefixes expanded).
3. *Prop. 3's width bound is false* (counterexample: K = 2, two winners under one prefix). Removed from the proof;
   E ⊇ N and the certificate are unaffected.
4. *Serving boundary.* `review_job.sh sclW/sclL/sclF`: wider first levels (88..600 first codes, borrowing the
   512 deeper code tokens, latency only), +1k/+3k prompt tokens, fusion on 1M SIDs with the scatter-max inside the
   timed graph, and p99 with a fallback rerun at M = 32.

Bug found while setting this up: under `--norm cbtrie`, `ExactEngine.exhaustive` gave the third code
lp(c|ab) = 0 (a single-token log-softmax), and `--check-exhaustive` built its reference without the engine's level
weights. Neither affected reported results: every exhaustive check on record is FP32 with unit weights under trie
or full scoring (`certT/V16`: exacttrie, trie, M=16, 300 users, 300 certified, 0 violations; `certV`: exact3 trie
300/300 and full-vocabulary no-suffix 190/200, 0 violations). BF16 runs of the single-bound engine did violate
(`sweepB`: 3 and 8 of 100 users), so precision matters for the certificate. The paper's "no violations" therefore
covers FP32, full depth, trie scoring only; the deployed decoder (FP16, cbtrie, bridged) is checked in `ver1-3`.

### Session 6 results (2026-11-15; runs rv_ctlA/B, rv_ver1-3, rv_sclW, rv_sclL2, rv_sclF/F2, brT_b2, brT_ce)

- **Controlled comparison (H100, FP16, one allocation per objective).** cbtrie: beam-50 5.13 ms / 970 users/s
  (B = 64) / HR@10 0.1681; certified full depth 4.21 / 1,301 / 0.1677 (top-10 overlap with beam 99.6%); + third-code
  bridge (22) 3.06 / – / 0.1706; + first-level bridge (18/26) 2.61 / 2,624 / 0.1687. Codebook (FlashRec's): beam
  5.21 / 970 / 0.1681; certified (M = 64) 4.45 / 958 / 0.1681 (98.2% certified); + bridge 3.40. MiniOneRec beam 8.34.
  **The paper's old claim "both engines run beam at the same throughput" was wrong**: it compared FlashRec's codebook
  beam with our full-vocabulary beam (457–489 users/s). Our codebook beam serves 905–970 users/s, ~2.2× FlashRec.
- **Late entry is the speed lever.** With bridges, M = 50 costs the same as M = 16 (2.61 vs 2.60 ms; full depth 4.64
  vs 4.21); all 581 multi-child prefixes (exhaustive scoring) 3.24 ms bridged, 6.33 ms full depth.
- **Verification (FP16, cbtrie).** Full depth: all 4,866 users certified at K = 10; vs the all-prefix run, 117
  lists differ only by FP16 near-ties (max gap 0.016); scorer check 500/500, 0 violations. Bridged: 4,866 certified,
  116 near-ties (max gap 0.022), 0 violations. FP32 cbtrie: recall@10 1.000 on 500 users. The bridged and full-depth
  *objectives* (both exhaustive) agree on top-1 for 79.6%.
- **Bridges on more label-free data.** First-level bridge on 38k train-split prompts: held KL 0.038 → 0.0215,
  top-10 prefix overlap 80.5 → 84.9%. Deployed decoder with both retrained bridges: top-1 agreement with full depth
  79.5 → 85.4%, top-10 overlap 77.2 → 82.5%, HR@10 0.1697 (+0.21 [−0.16, +0.58] vs full depth), 2.60 ms.
- **Serving boundary.** First-level width (synthetic, trie, full depth): certified 4.28 / 4.52 / 5.11 / 6.38 ms at
  88 / 176 / 352 / 600 first codes vs beam-50 (fused) 5.08 → 7.42 and unfused beam 6.49 ms flat: crossover ~600.
  Long prompts: certified 2.61 / 7.59 / 21.4 vs beam 5.10 / 11.5 / 37.0 ms at ~100 / 1.1k / 3.15k tokens (new
  streaming Triton kernels for P > 256; old kernels ran out of shared memory). 1M SIDs: 2.65–2.89 ms; fallback M = 16
  → 32 for 1/500 users, p99 2.98 ms. Fusion on 1M SIDs (random σ = 0.5 term): top-10 certified 16% at M = 16, 96% at
  64, 100% at 128 (2.97 ms), top-50 100% at 512 (3.19 ms); σ = 0.1 needs M = 64. Timings include the scatter-max and
  a 4 MB per-request copy.
- Paper (research/paper/main.tex) rewritten accordingly: Table 1 is the controlled comparison; the abstract,
  contributions and conclusion attribute the speed (1.2× certificate, rest late entry; 2.2× engine vs FlashRec).

## Session 7 (2026-11-16/17): applied settings (second review: normalization, breadth, context)

All Office, H100, FP16, batch 1; runs `ap_hier`, `ap_wide`, `ap_fullA/B/C`, `ap_ctx`, `ap_ctx2`
(`scripts/applied_job.sh`).
- **Full-vocabulary objective served exactly** (no forced suffix): beam-50 5.82 ms, HR@10 0.1624. Certified exact3
  M = 64: 5.22 ms, top-10 certified 94%; M = 256: 6.20 ms, 97%; + third-code bridge (e22_w) M = 256: 4.55 ms, 99%.
  Every prefix (M = 2,488, row-chunked full-vocabulary LM head): 23.2 ms full depth, 13.2 ms bridged. Fallback
  (rerun uncertified with every prefix): M = 64 → 30/500 reruns, median 5.22, p95 28.1, p99 28.5 ms; bridged M = 256
  → 5/500, median 4.55, p99 17.5 ms. With the forced suffix (MiniOneRec's exact objective): M = 64 / N = 64 7.85 ms,
  52% top-10 certified; M = 512 / N = 512 16.3 ms, 89%; beam-50 8.34 ms. ⇒ normalization changes the *tail*, and the
  forced suffix is the expensive part.
- **First-level budget** (new `HierTrieEngine`, `--engine hier --first-budget A1`: prompt pass → exact s(a) → A1
  first-code rows from layer 18 → prefixes; unexpanded first codes bound by s(a)). A1 = 88 reproduces the two-forward
  engine (top-1 99.75%, identical HR@10) at +0.69 ms (3.34 vs 2.65). A1 = 48 / 32 / 16: top-10 certified 85 / 61 /
  28%, top-1 100 / 99.9 / 97%, HR@10 0.1685 / 0.1693 / 0.1689, 3.34 / 3.27 / 3.19 ms. Wide synthetic catalogs with
  bridges: two-forward 2.64 / 2.81 / 3.09 / 3.47 ms at 88 / 176 / 352 / 600 first codes (~1.6 µs per first code);
  A1 = 32 flat 3.2 ms (60–65% top-10 certified). The first-level bound s(a) is loose (confirms the session-3
  finding: mean 29 needed first codes at K = 10).
- **Long contexts.** Cached history (same T tokens for every user, held in the template cache): certified vs beam-50
  3.66 vs 7.19 (1k), 6.54 vs 13.09 (4k), 10.40 vs 20.70 ms (8k): a constant 2.0×. Uncached: 7.59 vs 11.5 (1.1k),
  21.4 vs 37.0 ms (3.15k); throughput at 3k uncached B = 16: 51 vs 32 users/s (1.6×, prefill-bound; 2.7× at short
  prompts).
- Bugs fixed: RoPE table had 4,096 positions (prompts beyond indexed out of range → CUBLAS internal error);
  full-vocabulary logits for thousands of rows OOM'd → row-chunked LM head. Note: `--check-exhaustive` compares with
  the full-depth objective, so for bridged engines it reports "violations" that are objective differences.

## Session 8 (2026-11-17): a real 8,192-code first level (OpenOneRec)

OpenOneRec-1.7B (Qwen3, 3 × 8,192 RQ-Kmeans codes) on its RecIF benchmark; runs `oo_video`, `oo_videoF`, `oo_ad`,
`oo_product` (`scripts/openonerec_job.sh run TASK N`, analysis `scripts/openonerec_analysis.py`). Reference
implementation in HF Transformers (tree attention over the cached prompt, BF16; node logits match sequential decoding
up to BF16 rounding, max |Δlogit| ≤ 0.56, lse equal to 1e-3). Counts are instance-optimal: first codes with
s(a) > τ_K and prefixes with U2 > τ_K, τ_K the exact K-th score. No latency (our engine is Qwen2-only).
- Data: prompts = RecIF `messages` (JSON string, content parts joined) with the chat template (thinking off) +
  `<|sid_begin|>`; ground truth = SIDs in `metadata['answer']` (8.9 / 3.6 / 5.8 per request, all in the catalog).
  Catalog = the benchmark's item table (sid2pid.json for video/ad: 1.52M SIDs, 6,847 first codes, 993k prefixes;
  sid2iid.json for product: 1.29M, 2,628, 532k) or the full video/ad corpus (video_ad_pid2sid: 14.6M SIDs, 7,670
  first codes, 4.7M prefixes). Keys pack SIDs as (a·8192 + b)·8192 + c. Prompt p50 2,452 / 724 / 910 tokens.
- Full-vocabulary (the model's objective) and codebook normalization give identical results: the model puts almost
  all mass on valid codes. Every request certifies at every K ≤ 512.
- Exact top-10 needs (p50 / p90) first codes 250 / 551 (video), 142 / 293 (corpus), 65 / 89 (ad), 99 / 154 (product);
  prefixes 17 / 37, 11 / 19, 16 / 22, 17 / 26. Trie normalization: 118, 122, 57, 83 first codes. Top-32: 638, 465,
  109, 182 first codes. Denser catalog → fewer first codes (the K-th score rises).
- Budget A1 / M certifying top-10: 256/64 52 / 82 / 100 / 98%; 512/64 86 / 96 / 100 / 100%; 1024/256 95 / 100 / 100 /
  100%. Top-1 with A1 = 64: 94 / 100 / 99 / 95%.
- Beam (trie-constrained, same objective) recall of the exact top-10: beam-32 0.52 / 0.68 / 0.89 / 0.91 (whole
  top-10 for 3 / 9 / 41 / 43% of requests); beam-128 0.85 / 0.95 / 1.00 / 1.00. Top-1: beam-32 94–100%.
- Hit@32 (any returned SID among the targets), exact vs beam-32: video .270 vs .220 (+5.0 [+0.5, +10.0], paired
  bootstrap), beam-128 .250 (+2.0 [−2.0, +6.0]); corpus .235 vs .200 (+3.5 [−1.0, +7.5]); ad .227 vs .220; product
  .213 vs .217 (n.s.).
- Paper: RQ6 paragraph + Table 7 (`tab:openonerec`), abstract, contributions and limitations updated.

## Session 9 (2026-11-19): OpenOneRec latency in our engine; paper restructured

Engine ported to Qwen3 (`model.py`: no QKV bias, `head_dim` from the config, q_norm/k_norm before RoPE) and a
shared-prefix attention kernel for many rows (`kernels.prefix_attention`: a program takes a block of rows × query
heads of one KV group and streams one prompt chunk once for all of them; chunks merged with the rows' own slots by
log-sum-exp; self-check 1.3e-3 vs dense FP32). `scripts/openonerec_latency.py`: a budget (A1, M) keeps the A1 best
first codes by s(a), then the M best prefixes by U2, then scores their items; A1 = M = B is trie-constrained beam-B,
so beam and certified search run the same code. Certificate: τ_K ≥ max(s(a) of first unexpanded first code, U2 of
first unexpanded prefix). Prompt forward = one CUDA graph per request at its exact length; the two decode forwards +
selection + certificate = one CUDA graph per budget; torch.compile fuses each layer's small ops (without it the
Qwen3 layer was launch-bound: beam-32 decode 12.6 ms → 5.9 ms, prefill timings erratic until graphed).
LM head writes FP32 logits from BF16 inputs (`torch.mm(..., out_dtype=float32)`): BF16 logits of magnitude ~30 round
in 0.125 steps and doubled the largest disagreement between budgets on video (0.18 → 0.09 nats).
Runs `oo_latV2` (video, corpus), `oo_latA2` (ad, product): H100, batch 1, same requests as Session 8
(`openonerec_job.sh latency TASK N REF`, analysis `scripts/openonerec_latency_analysis.py`). BF16-logit runs
`oo_latV`, `oo_latA` superseded.
- Prompt forward p50: 19.2 / 19.1 / 6.9 / 7.7 ms (video / corpus / ad / product).
- Decode p50: beam-32 6.9 / 6.9 / 6.3 / 6.3 ms; beam-128 10.0 / 10.0 / 8.1 / 8.1. Budgets: 256/64 11.9 / 11.8 / 9.7 /
  9.6; 512/64 15.0; 1024/256 22.1 / 22.1 / 20.6 / 20.8; 2048/256 34.4 / 34.4 / 31.9 / 32.0; 4096/512 57.5 (product: all
  2,628 first codes, 38.0). Wide expansions are compute-bound at ~10 µs per extra first-level row.
- cert@10 per budget: beam-32 0.5 / 3.0 / 5.7 / 5.3%; beam-128 12.5 / 44.5 / 98.3 / 75.7%; 256/64 52 / 86 / 100 / 98%;
  512/64 88 / 97 / 100 / 100%; 1024/256 95 / 100 / 100 / 100%; 4096/512 100%. Top-1 at 64/16: 93.5 / 100 / 99.3 / 94.7%.
- Policy 256/64 → 1024/256 → 4096/512 (wall clock incl. host check), top-10: p50 12.1 / 12.0 / 9.7 / 9.7 ms, mean
  25.4 / 15.1 / 9.7 / 10.0, p99 91.6 / 34.5 / 9.8 / 30.6; 100% certified. End to end vs beam-32: p50 +29 / +20 / +27 /
  +25%, mean +73 / +32 / +26 / +28%. Starting at 512/64: video p50 15.0, mean 19.9. Top-32 (same policy): p50 34.1 /
  34.1 / 9.7 / 9.8 ms.
- Numerics: engine vs sequential HF re-score 0.10 / 0.10 / 0.10 / 0.24 nats max; top-10 overlap with the Session 8
  reference search 0.95 / 0.96 / 0.90 / 0.93; certified budgets disagree only by near-ties within 0.09 / 0.12 / 0.26 /
  0.22 nats of the tenth score (batch-shape-dependent BF16 rounding). Beam recall and hit rates in the paper come from
  the Session 8 reference, where beam and exact read the same cached scores; the engine reproduces the video hit@32
  gap (exact − beam-32 +6.0 [+1.5, +11.0]).
- Paper rewritten as one story rather than amendments: new abstract (problem → idea → techniques → results on both
  models), introduction and contributions, Setting introduces both models, method §3.3 "a budget per level" (beam
  search = the budget that never checks), RQ6 "an industrial-scale tokenizer" with a merged node-count + latency table,
  RQ7 "serving conditions" (full-vocabulary objective, long histories), new limitations and conclusion.
- Paper restructured to RecSys conventions after reading 15 papers in the area (TIGER, HSTU, LC-Rec, OneRec, Semantic
  IDs, AtSpeed, xGR, PQTopK, EAGLE, RAILS, gSASRec, ECR, RecSys'25 best paper) and the RecSys 2026 call (long paper:
  8 content pages, appendices included, references excluded). Now: Intro → Related Work → Preliminaries (SIDs,
  scores, constrained beam search, problem) → Method (certificate, two-sided bounds, budget per level, late entry,
  fusion, implementation) → Experiments (setup with datasets table; RQ1–RQ5 each ending in an answer) → Discussion
  and Limitations → Conclusion → Appendix A proofs. 8 pages with references (~6.8 content). Abstract ~200 words with
  three headline numbers; contributions qualitative; internal name "cbtrie" → "hybrid scoring". Detail moved to
  `research/paper/supplement.tex` (builds against main via xr; `scripts/paper_build.sh` builds both).
