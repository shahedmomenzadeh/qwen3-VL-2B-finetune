# Algorithmic & Empirical Post-Training Report: From v1 (QLoRA + Vanilla GRPO) to v2.1 (Cold-Start SFT + Hardened RLVR)

**Model:** `Qwen/Qwen3-VL-2B-Instruct` (`qwen3_vl`, 24-layer ViT, $p=16$, $2\times2$ spatial merge $\Rightarrow 32\times32$ px/token, DeepStack fusion, Interleaved-MRoPE, 28-layer LLM, $|V|\approx 152\text{k}$)  
**Domain:** Cataract surgery video understanding (MCQ perception, 13-phase ontology recognition, boundary detection, temporal interval localization, full-procedure narration)  
**Codebase lineage:** `ebe4636` (v1) $\longrightarrow$ `87db603` (v2) $\longrightarrow$ `81a83cc` / `e43d3f7` (v2.1, branch `training-optimization`)

---

## Abstract

We document the algorithmic, mathematical, data-distributional, and empirical evolution of our surgical VLM post-training pipeline from **v1** (4-bit QLoRA SFT $\to$ vanilla GRPO) through **v2** (native `bf16` full-FT Cold-Start SFT $\to$ Composite RLVR) to **v2.1** (hardened RLVR following full post-mortem analysis of the SFT v2 and step-275 RLVR v2 runs on Hugging Face). SFT v2 converged cleanly (`100%` JSON validity, `75.43%` unbiased MCQ, `0` CJK artifacts) and serves as a reusable base. However, inspecting `checkpoint-275/difficulty_cache.json` and `trainer_state.json` from RLVR v2 uncovered two critical failure modes: (1) **reasoning language/CJK drift** (`0% → 8.1%`, MCQ `78.6% → 72.6%`) induced by a **two-sided $k_3$ divergence bug in PAPO** with `β=0.0`, and (2) **phase collapse to `P02` (`Viscoelastic`)** (`93.0%` pass on `P02`, `1.3%` on all other phases) induced by **`CATARACT_PHASE_DAG` hub reward hacking** and a **LUFFY rescue lockout**. We also identified `645` unused critic-accepted `PH_*` clips and strong dataset shortcuts (duration-aware blind temporal baselines and `visual_observation` option-length bias). **RLVR v2.1** fixes all code, reward, sync, and dataset-balance defects, verified via unit tests and a live 8 GB RTX 4060 smoke run, ready for RTX 4090 (48 GB) training.

---

## 1. High-Level Summary of Algorithmic Changes (v1 → v2 → v2.1)

| Dimension | Legacy v1 (`ebe4636`) | v2 (`87db603`) | Hardened v2.1 (`81a83cc` / `e43d3f7`) |
|---|---|---|---|
| **Precision & Merge** | 4-bit NF4 QLoRA; `fp16` merge bug | Native `bf16`; verified `bfloat16` merge | Native `bf16`; clean Hub uploads (`checkpoint-*`/`optimizer.pt` ignored) |
| **SFT Stage** | 2 ep QLoRA + Stage 2 loop | 1 ep full-FT `bf16` (**complete, reusable**) | Reuses `shahedm2001/qwen3-vl-2b-cataract-sft-v2` |
| **RL Policy & KL** | Vanilla GRPO (`G=4, β=0.04`) | SAPO + Dr. GRPO (`G=8, β=0.0, LR=5e-5`) | SAPO + Dr. GRPO (**`G=6, β=0.015, LR=2e-5`**, exact LoRA KL anchor) |
| **PAPO Grounding** | None | Two-sided `-λ·k3(ℓ_mask - ℓ_clean)`, `λ=0.05` | **One-sided hinge `margin`** (`+λ·ReLU(1-(ℓ_clean-ℓ_mask))`), **`λ=0.0`** default |
| **Phase Reward & DAG** | Sparse 0/1 + substring hack | `0.3` DAG partial credit + `P02↔P07/P08` hub edges | **`phase_dag_partial_credit=0.0`**, pruned DAG, `is_correct`-gated coherence |
| **Language & MCQ Hygiene** | None | `+0.05` MCQ bonus via `has_structured_obs` bypass | **CJK drift guard (`-0.1` penalty, raw + decoded JSON)**; clinical-keyword MCQ coherence |
| **GRESO & LUFFY** | None | GRESO only at `BS=1, min_obs=2`; LUFFY `task_r <= 0.05` | **Multi-prompt GRESO** (`BS>=1`), **`min_obs_before_skip=1`**, discrete LUFFY **`not any(grp_flags)`** |
| **GRPO Train Mix** | `4,252` (96.9% YT dup, `B=50.4%`) | `2,515` (67% YT MCQ, 17% phase `431`) | **`2,205` balanced** (**49% phase `1,076`**, 33% MCQ `729`, 18% temporal `400`; `0` leakage) |
| **HF Resume Telemetry** | Manual | `metrics.jsonl` overwritten on fresh resume | Restores prior `metrics.jsonl` from Hub on resume |

---

## 2. Empirical Results: SFT v2 (Complete) & RLVR v2 (Step 275/315 Post-Mortem)

### 2.1 Stage 1 — Cold-Start SFT v2 (`shahedm2001/qwen3-vl-2b-cataract-sft-v2`)
- **Training:** Full-parameter `bf16` (`224/224` steps, `1` epoch, `LR=2e-5`, `MERGER_LR=2e-5`, `VISION_LR=3e-6`, `BS=2×GAS=8`, `NFRAMES=64`, `FULL_VIDEO_NFRAMES=160`, `liger_kernel=True`, SDPA fallback, `5.90 h`).
- **Convergence:** `train_loss`: `2.575 (step 1) → 1.424 (step 25) → 1.153` final; `eval_loss`: `1.0588 (100) → 1.0318 (200) → 1.0319 (224)`. Zero overfitting.
- **Full Validation (`grpo_val.json`, `n=589`, `NFRAMES=50`):**
  - `json_parse_rate = 100.0%` (`0` invalid JSON, **`0` CJK characters**), `avg_comp_tokens = 66.26`.
  - **MCQ (`n=411`):** **`75.43%`** (`visual_obs=83.94%`, `instrument=82.48%`, `step=59.85%`); balanced predictions (`A:110, B:98, C:104, D:99` vs. gold `102/103/103/103`).
  - **Phase (`n=105`):** `17.14%` exact / `0.2429` DAG (predicted `P07=38, P01=23`, `0%` recall on `P02/P04/P08/P11/P12/P13`).
  - **Boundary (`n=41`):** `exp_reward = 0.1871`, `MAE = 3.8951 s`.
  - **Temporal (`n=32`):** `avg_tIoU = 0.3771`, `tIoU@0.5 = 37.5%`.
- **Verdict:** Healthy, fluent `bfloat16` base model (`dtype: "bfloat16"` verified). Minor packaging issue: full-FT upload included `checkpoint-{100,200,224}` (~38.3 GB incl. `optimizer.pt`), fixed in v2.1 `hf_sync.py`.

### 2.2 Stage 2 — RLVR v2 (`checkpoint-275/315`, A100 80 GB, SDPA)
Measured speed: median **`185.0 s/step`** (`15.43 h` elapsed across 2 clean auto-resumed segments: steps `1–200` and `201–275`; `42.1 / 81.9 GB` VRAM at `GRPO_MICRO_PROMPTS=2, G=8`).

**Apples-to-apples Validation Progression (exact same 120 stratified val samples: `84 MCQ, 21 Phase, 8 Boundary, 7 Temporal`):**

| Metric | SFT v2 (0) | Step 50 | Step 100 | Step 150 | Step 200 | Step 250 | Delta (0→250) | Blind Baseline (120-sub) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`reward_mean`** | **0.6542** | 0.6208 | 0.6220 | 0.6097 | 0.6291 | 0.6398 | −0.0144 | — |
| **`exact_acc`** | **0.6083** | 0.5833 | 0.5667 | 0.5667 | 0.5917 | 0.6000 | −0.0083 | — |
| **`mcq_acc` (n=84)** | **0.7857** | 0.7262 | 0.7024 | 0.6905 | 0.7143 | 0.7262 | **−0.0595** | 0.2500 |
| **`phase_exact` (n=21)** | 0.1429 | 0.0952 | 0.1429 | 0.1429 | 0.1429 | 0.1429 | `0.0000` | — |
| **`phase_dag` (n=21)** | 0.2286 | 0.1667 | **0.2714** | **0.2714** | **0.2714** | 0.2571 | +0.0285 | — |
| **`boundary_exp` (n=8)** | 0.1985 | 0.2605 | 0.1893 | 0.2621 | 0.2522 | **0.2941** | **+0.0956** | 0.5584 |
| **`boundary_mae` (n=8)** | 4.025 s | 3.850 s | 3.450 s | 2.700 s | 2.071 s | **1.975 s** | **−2.050 s** | 1.125 s |
| **`tiou_mean` (n=7)** | 0.3383 | 0.6308 | **0.6756** | 0.6374 | 0.6602 | **0.6608** | **+0.3225** | 0.5369 |

### 2.3 Root-Cause Analysis of the Two v2 Failure Modes

1. **Failure Mode A — Two-Sided PAPO $k_3$ Bug + `β=0.0` → Language / CJK Collapse:**
   Minimizing $-\lambda_{\text{PAPO}}\,k_3(\Delta)$ where $\Delta = \ell_{\text{mask}} - \ell_{\text{clean}}$ and $k_3(\Delta) = e^{\Delta} - \Delta - 1$ is **U-shaped**. Whenever $\ell_{\text{clean}} < \ell_{\text{mask}}$ ($\Delta > 0$), gradient descent pushes $\ell_{\text{clean}}$ **down** with exponential slope $e^\Delta - 1$. Without any SFT KL anchor (`β=0.0`):
   - `papo_kl` grew **19×** (`0.032` in steps 1–50 $\to$ `0.608` in steps 151–200), so `0.05 × papo_kl` (`0.030`) exceeded `|grpo_loss|` (`0.016–0.027`).
   - `grad_norm` jumped **7×** (`0.142 → 0.977`, spike `2.412` at step 171 with `json_valid=0.828` and `trunc=10.9%`).
   - Verified-correct SSR completions in `checkpoint-275/difficulty_cache.json` (`1,607` traces) degraded from clean clinical English to gibberish and Chinese code-switching:
     `Q1 (1–55): 0.0% CJK` → `Q2 (56–110): 0.0%` → `Q3 (111–165): 4.3%` → `Q4 (166–220): 6.5%` → `Q5 (221–275): 8.1%`.

2. **Failure Mode B — `P02` DAG Hub Reward Hack + LUFFY Rescue Lockout:**
   In v2, `P02` (`Viscoelastic`) had the highest DAG degree (`{P01, P03, P07, P08}`) and highest class count (`69` train prompts), and `coherence_bonus` fired whenever `task_reward > 0.0`. Guessing `P02` earned `1.05` on `P02` and `0.35` on 4 other phases. Worse, LUFFY required `max(grp_task_r) <= 0.05`, so `0.30` partial credit **disabled rescue** on `0%`-accuracy groups:
   - Steps `~1–137`: `P02` pass rate `53.0%` vs. non-`P02` `8.5%`.
   - Steps `~138–275`: `P02` pass rate **`93.0%`** vs. non-`P02` **`1.3%`** (`P03/P07/P08` exact pass **`0.0%`**, yet `mean_R = 0.295`).

3. **Dataset Shortcut Audit (Raw Archive Inspection):**
   - **Duration-aware blind temporal heuristics** (zero vision, reading clip duration $T$ from frame metadata):
     - Boundary $0.34 \cdot T$: **Val `exp=0.5231` (`MAE=1.16 s`), Test `exp=0.5176` (`MAE=1.33 s`)**.
     - Temporal $[8.4,\ \max(9.4,\ T-1.0)]$: **Val `avg_tIoU=0.6563` (`@0.5=68.8%`), Test `avg_tIoU=0.7159` (`@0.5=75.9%`)** — matching v2 step 250 (`0.6608`).
   - **MCQ longest-option shortcut:** `visual_observation` = **`79.3%` Train / `78.1%` Val / `80.2%` Test** (`step_id`: `54.0%/48.2%/51.2%`, `instrument_id`: `30.1%/32.8%/29.0%`).
   - **Template-only `reference_reasoning` in original `PH_*` GRPO tasks:** Original `grpo_*_grpo.jsonl` records lacked visual cues; sibling `clip_*_sft.jsonl` files provide genuine critic-accepted visual descriptions.

---

## 3. Core RLVR v2.1 Mathematical Formulation

### 3.1 Policy Objective (`SAPO` Default + Dr. GRPO)
With $\delta_{b,t} = \mathrm{clamp}(\ell_\theta(y_{b,t}) - \ell_{\text{old}}(y_{b,t}), -20, 20)$, $r_{b,t} = e^{\delta_{b,t}}$, Dr. GRPO centered advantage $A_{i,g} = (R_{i,g} - \mu_i)\,\mathbb{1}[\sigma_i > 10^{-6}]$ (`advantage_scale="none"`), and asymmetric sigmoid gate $(\tau_+, \tau_-) = (1.0, 1.05)$:
$$\mathcal{L}^{\text{SAPO}}_{b,t} = -\sigma\!\big(\tau(A_b)(r_{b,t}-1)\big)\frac{4}{\tau(A_b)}\,A_b.$$
Pluggable alternatives remain supported (`dapo`, `gspo`, `cispo`, `grpo`, plus optional `Clip-Cov`). Rescued SSR/LUFFY traces replace the lowest-reward rollout in-place using LUFFY policy shaping ($\gamma = 0.1$):
$$\mathcal{L}^{\text{LUFFY}}_{b,t} = -\frac{p_\theta(y_{b,t})}{p_\theta(y_{b,t}) + \gamma}\,\max(A_b, 0).$$

### 3.2 v2.1 Fixes to PAPO, KL Anchor, LUFFY Gate, and GRESO
1. **One-Sided Bounded PAPO Margin Hinge (`papo_loss_mode="margin"`, default `PAPO_WEIGHT=0.0`):**
   Restricted strictly to positive-advantage, non-LUFFY, non-GRESO-skipped rollouts $b^*$:
   $$\mathcal{L}_{\text{PAPO-margin}} = \frac{1}{\sum_t M_{b^*,t}}\sum_t M_{b^*,t}\,\min\!\Big(2.0,\ \max\!\big(0.0,\ 1.0 - (\ell_{\text{clean},t} - \mathrm{sg}(\ell_{\text{mask},t}))\big)\Big).$$
   Unlike v2's U-shaped $k_3$, the gradient $\nabla_{\ell_{\text{clean}}} \mathcal{L}_{\text{PAPO-margin}}$ is strictly $\le 0$ when $\ell_{\text{clean}} < \ell_{\text{mask}} + 1.0$ (pushing $\ell_{\text{clean}}$ **up**) and identically $0$ once satisfied (zero runaway).
2. **Exact Frozen Reference KL Anchor (`BETA=0.015`, `LR=2e-5`):**
   $$\mathcal{L}_{\text{KL}} = \frac{1}{\sum_{b,t} M^{\text{active}}_{b,t}}\sum_{b,t} M^{\text{active}}_{b,t}\,k_3\!\big(\mathrm{clamp}(\ell_{\text{ref}} - \ell_\theta, -20, 20)\big),$$
   excluding GRESO-skipped rows and restoring CPU-snapshotted non-LoRA merger weights inside `_frozen_reference_context()`.
3. **Discrete LUFFY Rescue Gate:**
   - Discrete tasks (`MCQ`, `phase`): trigger rescue whenever **`not any(is_correct_flags)`** ($0\%$ exact accuracy — partial credit can never block rescue).
   - Continuous temporal tasks: trigger when `not any(is_correct_flags)` and `max(task_reward) <= 0.15`.
4. **Multi-Prompt GRESO (`min_obs_before_skip=1`):**
   Works for any `batch_size >= 1` via per-row weights $w_b$ (`0.0` skipped, `1.25` frontier, `1.0` anchor/hard). Setting `min_obs_before_skip=1` unlocks Epoch-2 pre-rollout skipping of saturated all-pass prompts from Epoch 1 (`~89.3%` verified skip rate at `easy_replay_prob=0.10`).
5. **Composite v2.1 Loss:**
   $$\mathcal{L}_{\text{total}}(\theta) = \frac{\sum_{b,t} w_b M^{\text{pg,cov}}_{b,t}\big[\mathbb{1}[m^{\text{LUFFY}}_b]\mathcal{L}^{\text{LUFFY}}_{b,t} + \mathbb{1}[\neg m^{\text{LUFFY}}_b]\mathcal{L}^{\text{pol}}_{b,t}\big]}{\max(1,\sum_{b,t} w_b M^{\text{pg,cov}}_{b,t})} + \beta\,\mathcal{L}_{\text{KL}} + \lambda_{\text{PAPO}}\,\mathcal{L}_{\text{PAPO-margin}}.$$
   `training_step` now returns consistent loss scale regardless of whether `GRPO_MICRO_PROMPTS < BS` or `>= BS`.

---

## 4. Hardened Deterministic Reward (`src/train/reward_funcs.py`)

- **Strict Exact Phase Default (`phase_dag_partial_credit=0.0`):** Exact canonical `P01..P13` match gives `1.0`, wrong phase gives `0.0` (no `P02` reward hack). `CATARACT_PHASE_DAG` also drops `P02↔P07/P08` hub edges for optional partial-credit ablations and eval `dag_score` reporting.
- **Strict Coherence Bonus Gating (`+0.05`):**
  - **Phase:** strictly requires `is_correct == True` (not `task_reward > 0`), domain keyword match, and no CJK.
  - **MCQ:** removed the `has_structured_obs` bypass — requires `len >= 30`, clinical/surgical keywords, and no CJK.
- **CJK Language-Drift Guard:** Checks both raw `prediction` **and** decoded `reasoning_text` (catching `\uXXXX`-escaped JSON CJK). Any match applies `-0.1` to `format_reward` (clamped at `neg_penalty=-0.2`) and forces `coherence_bonus = 0.0`.
- **Format & Overlong Shaping:** Invalid JSON / missing keys / reasoning `< 15` chars / invalid timestamps receive `-0.2`; DAPO soft overlong shaping applies in `(L_max - L_buf, L_max]`.

---

## 5. Rebalanced v2.1 Dataset (`data/optimized/dataset_prep_report.json`)

All **`4,484 / 4,484`** videos probed OK (`8,345` cache entries). Train/Val/Test procedure isolation verified with **`0` leakage** (`sft_grpo_yt_proc_overlap = []`, `exact_prompt_video_dup_sft_grpo = 0`, `Test` procs in Train/Val = `0`):

| Split | Total | Breakdown | Notes |
|---|---:|---|---|
| **`sft_train.json`** | `3,574` | `1,738` JSON MCQ, `925` `PH_*` desc, `580` YT desc, `253` `PH_*` JSON, `54` full video, `24` temporal | Unchanged from v2; `A/B/C/D = 538/538/537/536` |
| **`sft_val.json`** | `689` | `411` JSON MCQ, `137` YT desc, `128` `PH_*` desc, `13` full video | Unchanged from v2 |
| **`grpo_train.json`** | **`2,205`** | **Phase `1,076` (49%)**, **MCQ `729` (33%)**, **Temporal `400` (18%)** | `+645` unused critic-accepted `PH_*` clips enriched w/ sibling visual descriptions; MCQs downsampled (`step: 337, inst: 196, vis: 196`, `A/B/C/D = 186/182/187/174`) |
| **`grpo_val.json`** | `589` | `411` MCQ, `105` phase (`P01..P13`), `41` boundary, `32` temporal | Byte-for-byte identical counts to v2 |
| **`grpo_test.json`** | `696` | `486` MCQ, `107` phase, `49` boundary, `54` temporal | Strictly held-out `Test/` only |

**`grpo_train.json` combined phase class counts (`n=1,076`):**  
`P01:111  P02:124  P03:86  P04:80  P05:81  P06:104  P07:80  P08:79  P09:84  P10:82  P11:18  P12:85  P13:62`.

---

## 6. Verification & RTX 4090 (48 GB) Execution Profile

- **Unit Tests (7/7 PASS):** Reward hardening (raw + escaped CJK, `P02` hub removal, clinical-keyword MCQ gate), `GRPOArguments` defaults, PAPO one-sided margin autograd direction & zero-grad saturation, multi-prompt GRESO masking (`batch_size=2`), LUFFY discrete gate, `hf_sync` ignore patterns & `metrics.jsonl` restore, `evaluate_suite` DAG + duration-aware blind baselines, and GRESO `min_obs_before_skip=1` (`89.3%` easy skip rate).
- **Live RTX 4060 Laptop GPU (8 GB) Smoke Test (`lite_rlvr_v2_test.sh`):** Ran `8/8` steps across `2` epochs on `7` prompts (`1` per GRPO task type) from offline `hf_cache` base model with SDPA fallback (`exit 0`, `135.4 s` train / `414 s` total incl. `bf16` merge): finite smooth loss (`-0.3827 → -0.4077`), `approx_kl: 0 → 0.00191`, `grad_norm: 0.139–0.256`, `LUFFY`, `NoisyRollout`, and `T-GRPO` all active, `difficulty_cache.json` tracking all `7` prompts (`upd_counts={2}`), merged `model.safetensors = 4,255,140,312` bytes `bfloat16`.
- **RTX 4090 (48 GB) Target Profile (`train_grpo_v2.sh` defaults):** `GRPO_MICRO_PROMPTS=1, BS=2, GAS=4, G=6, EPOCHS=2 (552 steps), EVAL_STEPS=100` — peak VRAM **`~22–28 GB / 48 GB`**, total budget **`~20 h` with `flash-attn`** or **`~26 h` with SDPA** (incl. Epoch-2 GRESO speedup + final Val/Test eval).
- **Remaining Limitations:** Raw temporal `.mp4` files retain their original prefix/suffix padding (`evaluate_suite.py` now logs duration-aware blind baselines alongside model scores, and `blind_shortcut_audit.py` measures visual grounding directly). Full unseen v2.1 Test results await completion of the RTX 4090 run.
