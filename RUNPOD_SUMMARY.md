# RunPod summary: Scope RLVR on Inkling-2-Mini (BF16), 2x H200

What was changed on the 2026-12-01 RunPod session to take the Scope RLVR runbook from setup to a working RL smoke
test, and why. Code changes are on branch `runpod-2gpu-bf16-rlvr` (commit `cea83a93`).

## TL;DR

- Runbook steps 1–5 ran. Step 6 (RL) passed a 5-step smoke test on **2x H200** (the runbook assumed 4).
- New: a **BF16 merge script** for the Scope adapter (the missing piece in step 3).
- The answer **JSON schema is enforced at eval time only**. prime-rl refuses it for RL train rollouts (see
  [Why RL training does not use the output schema](#why-rl-training-does-not-use-the-output-schema)), so train
  rollouts are free-form and the model learns the format from the reward.
- **Full fine-tune, not LoRA**: prime-rl's Inkling 2 vLLM plugin cannot serve LoRA adapters. It fits on 1 trainer GPU
  with Sign-SGD + full CPU offload + activation offloading.
- Smoke test: train pass rate 14.1% → 24.4% and schema failures 81.5% → 70.6% over 5 steps; peak trainer memory
  128 GiB of ~140; ~5–7 min per step.

## The machine

| | |
|---|---|
| GPUs | 2x NVIDIA H200 (141 GB each) |
| OS / Python | Ubuntu 24.04.5, Python 3.12.3 |
| RAM | 1.5 TB host, **377 GB container limit** (cgroup) |
| Disk | 500 GB overlay (169 GB free after the session) |

## Updated runbook (what actually works on this pod)

```bash
cd /workspace/prime-rl-inkling2
source $HOME/.local/bin/env

# Step 2: PY must be an absolute path (the script cd's into a temp dir first)
PY=/workspace/prime-rl-inkling2/.venv/bin/python bash scripts/scope_rlvr/build_climb_bundles.sh ag-intake-classifier
uv run python scripts/scope_rlvr/check_scorer.py --app ag-intake-classifier

# Step 3: download + convert, then the new BF16 merge
uv run hf download thinkingmachines/Inkling-2-Mini --local-dir /workspace/models/Inkling-2-Mini
uv run python tools/convert_inkling2_to_bf16.py /workspace/models/Inkling-2-Mini
uv run python tools/merge_lora_into_inkling2_bf16.py \
  --base /workspace/models/Inkling-2-Mini-BF16 \
  --adapter /workspace/scope_train/outputs/lora_inkling2mini_scope_narrated_v1 \
  --out /workspace/models/Inkling-2-Mini-scope-bf16

# Step 4: TP=2 (only 2 GPUs), eval with the schema overlay
uv run inference --vllm.model /workspace/models/Inkling-2-Mini-scope-bf16 --vllm.tensor-parallel-size 2
uv run python scripts/scope_rlvr/make_schema_overlays.py --app ag-intake-classifier   # once per app
uv run eval @ dev/examples/scope-rlvr/eval.toml @ dev/examples/scope-rlvr/schema/ag-intake-classifier.eval.toml \
  -m /workspace/models/Inkling-2-Mini-scope-bf16 --no-monitors.prime

# Step 5: sweep (schema on by default; --key-file /dev/null now works)
uv run python scripts/scope_rlvr/sweep_pass_rate.py --app ag-intake-classifier \
  --model /workspace/models/Inkling-2-Mini-scope-bf16 --key-file /dev/null --out sweeps/ag-intake-classifier
# then stop the server (RL starts its own)

# Step 6: RL with both overlays (the GPU split is in the overlay, so no G=... flags)
C="@ dev/examples/scope-rlvr/rl.toml @ dev/examples/scope-rlvr/schema/ag-intake-classifier.rl.toml @ dev/examples/scope-rlvr/gpu/2xh200.toml"
uv run rl $C --no-monitors.wandb --dry-run
uv run rl $C --no-monitors.wandb --max-steps 5 --run.name scope-smoke
uv run rl $C --no-monitors.wandb --run.name scope-ag-v1
uv run rl $C --no-monitors.wandb --run.name scope-ag-v1 --resume
```

## Code and config changes (in the repo)

| File | Change | Why |
|---|---|---|
| `tools/merge_lora_into_inkling2_bf16.py` | **New.** Merges the Scope LoRA adapter (attention + 128 experts) into the BF16 checkpoint. | Step 3's merge script did not exist. The bundle's `merge_lora_into_inkling.py` only writes back into the NVFP4/MXFP8 release. |
| `environments/scope_rlvr/scope_rlvr/schema.py` | **New.** The app's `OutputModel` as the strict JSON schema the Agents SDK sends, wrapped as vLLM `structured_outputs`. | One source of truth for the answer schema, used by the sweep and the overlays. |
| `scripts/scope_rlvr/make_schema_overlays.py` | **New.** Writes `dev/examples/scope-rlvr/schema/<app>.eval.toml` and `<app>.rl.toml`. | Adds the schema to configs without editing the base TOMLs (the schema is ~180 lines of TOML). The RL overlay covers eval sources only. |
| `dev/examples/scope-rlvr/schema/ag-intake-classifier.{eval,rl}.toml` | **New, generated.** | Output of the script above. Regenerate if the app's `schema.py` changes. |
| `dev/examples/scope-rlvr/gpu/2xh200.toml` | **New.** Compute overlay: 1 trainer + 1 inference GPU, `offload = "full"`, Sign-SGD (lr 1e-6, wd 0.01), activation offloading on, `pad_to_seq_len`, vLLM TP=1, `max_model_len` 8192, `expandable_segments`. | Makes full-parameter RL fit on 2 GPUs (see [Fitting RL on 2 GPUs](#fitting-rl-on-2-gpus)). |
| `scripts/scope_rlvr/sweep_pass_rate.py` | `--schema/--no-schema` (default on), recorded in `keep.json`. An empty key file now falls back to `"EMPTY"`. | Sweep under the same decoding as eval. `--key-file /dev/null` from the runbook crashed: the OpenAI client rejects an empty key. |
| `dev/examples/scope-rlvr/rl.toml` | `[model] name` → `/workspace/models/Inkling-2-Mini-scope-bf16`. `ids_file` uncommented. Header rewritten. | Runbook step 5. The old header said "NOT RUN YET". |
| `sweeps/ag-intake-classifier/keep.json` | **New.** Schema-on sweep: 33 mixed cases (the `ids_file` RL uses). | `rl.toml` reads it. |
| `sweeps/ag-intake-classifier-noschema/keep.json` | **New.** Schema-off sweep, for reference. | Evidence for the free-form decision. |
| `uv.lock` | `scope-rlvr` workspace member added. | Expected from `uv sync --package scope-rlvr` (runbook step 1). |

`samples.jsonl` from the sweeps is not committed (`.gitignore` excludes `*.jsonl`). It is still on the pod under
`sweeps/`. Neither file contains the answer key.

### The BF16 merge

- Same delta math, name map and gate/up row order as the bundle's NVFP4 script (that script verified them against
  the PEFT forward pass). LoRA scale alpha/r = 32/16 = 2.0.
- Every merged tensor is BF16, so `W_new = stochastic_round_bf16(W + ΔW)`, seed 0. Round-to-nearest would drop
  much of the adapter, because many deltas are smaller than one BF16 step.
- Checks: all 336 adapter tensors are used, every shape matches, and every target tensor is touched. Per tensor,
  `applied_proj ≈ 1.00` (the full intended change is applied on average) and cosine(applied, intended) ≈ 0.99.
  Took 57 s. `merge_report.json` sits next to the merged model.

## Results

### Step 4: held-out check (ag-intake-classifier, 48 held-out cases)

| Run | Strict | Soft |
|---|---|---|
| Fine-tuned, NVFP4 merge, **with tools** (old run, `eval_store/inkling2mini_scope_narrated_v1`) | 85.4 | 93.4 |
| Base model, no tools (old run, `eval_store/inkling2mini_base_notools`) | 79.2 | 92.0 |
| **BF16 merge, no tools, schema enforced** (`response_format`) | **75.0** | **92.9** |
| Same, schema via the `structured_outputs` overlay (rerun) | 70.8 | 91.7 |
| Same, **no schema** (`eval.toml` as written in the runbook) | ~10 | 46/52 runs failed `schema_error` |

- The runbook's **88.9 strict** target is not comparable. It is the average over 27 apps, with tools, from
  `METHODOLOGY.md`. The like-for-like reference for this app is 85.4 (with tools).
- Greedy vLLM output is not bit-exact across runs: the same model scored 75.0 and 70.8 (±2 cases of 48).
- Soft accuracy matches the old fine-tuned run (92.9 vs 93.4), so the merge looks sound.

**Why 75.0 is below the base model's 79.2.** The old base no-tools run **reasoned before every answer** (48/48
cases, median ~975 output tokens) even though its config says `effort: none`. The old fine-tuned run did its
working out through ~4.6 narrated tool calls per case. The new run does neither: thinking off, no tools, JSON
straight away (median 342 tokens). Its losses cluster on the fields that need matching the fax to the right
`auth_export.csv` line (`linked_line_numbers`, `denial_type_check`, `filing_timeliness`, `evidence`), and 6 of its 7
losses were passed by the fine-tuned model with tools. Twelve cases flip between the runs (7 lost, 5 gained), so
part of the gap is noise. Not proven with a controlled run; the clean test is the BF16 base with thinking off vs on.

### Step 5: pass-rate sweep (41 train cases × 8 samples, temperature 1)

| | Schema on | Schema off |
|---|---|---|
| Always pass / always fail / mixed | 5 / 3 / **33** | 0 / 13 / 28 |
| Overall pass rate | 64.9% | 15.2% |
| Failed runs | 2.1% (all `bad_citation`) | 82.0% (mostly `schema_error`) |
| Cases with reward variance in the group | — | 30 / 41 |

### Step 6: RL smoke test (`scope-smoke`, 5 steps)

| Step | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `fail_schema_error` | 81.5% | 77.6% | 79.0% | 72.6% | 70.6% |
| Pass rate | 14.1% | 17.1% | 18.2% | 20.2% | 24.4% |
| Train reward | −1.03 | −0.96 | −0.92 | −0.80 | −0.70 |
| Trainer peak memory (GiB) | 124.2 | 125.3 | 127.3 | 125.3 | 128.1 |
| Mismatch KL | 0.0055 | 0.0054 | 0.0060 | 0.0065 | 0.0071 |

- Held-out reward with the schema enforced: 1.256 (policy v0) → 1.279 (v5). Dev: 0.737 → 0.803.
- ~2,500 tokens/s on the trainer, 5–7 min per step, so the 100-step run is about **10–13 hours**.
- One-time warm-up compile: 10 min on the first start, 2 min 40 s on the next start (compile cache).
- Final checkpoint: `outputs/scope-smoke/checkpoints/step_5`, **98 GB**.

## Why RL training does not use the output schema

**Short version: prime-rl refuses it on purpose, because constrained sampling would make the policy-gradient
update wrong.**

1. **Why we wanted it.** The held-out runs decode the answer under the app's JSON schema: the old harness's
   `responses_proxy.py` forwards the Agents SDK's `json_schema` to vLLM, which constrains the whole generation.
   Without it, the model writes citations as `{"document", "line_ids": [...]}` instead of
   `{"document", "start_line", "end_line"}`, and ~90% of answers fail validation.
2. **What happens if you add it.** With `structured_outputs` in `[orchestrator.train.sampling.extra_body]`,
   `uv run rl --dry-run` fails:
   `Policy source 'ag-intake-classifier' has unsupported sampling parameters: ['structured_outputs']`.
   This comes from `TrainSourceConfig.validate_policy_sampling` in
   `packages/prime-rl-configs/src/prime_rl/configs/orchestrator.py`.
3. **Why prime-rl blocks it.** GRPO weights each token by the ratio of the trainer's probability to the
   probability the token was sampled with. That only works if the trainer can reproduce the sampling distribution.
   prime-rl can do this for `top_p`/`top_k` truncation: vLLM records the sampling mask and the trainer
   renormalises over it ("sampling replay", `docs/inference.md`). It cannot replay a **grammar mask**. The rollout
   logprobs (`logprobs_mode = "processed_logprobs"`) would come from the masked distribution while the trainer
   scores the unmasked one. Every token the schema forced gets a biased ratio, which the docs say makes "training
   collapse". So the validator allows only parameters that don't change the distribution (`max_tokens`,
   `reasoning_effort`, `chat_template_kwargs`, …).
4. **What we did instead.**
   - **Eval sources keep the schema** (`schema/<app>.rl.toml` sets it under `[orchestrator.eval.sampling]`). Eval
     is never trained on, so the held-out numbers are scored exactly as before.
   - **Train rollouts are free-form.** The reward already gives a schema failure −1.5, below any valid answer. The
     no-schema sweep showed 30 of 41 cases still have reward variance within their group, so GRPO has signal. The
     smoke test confirms it: schema failures fell 81.5% → 70.6% in 5 steps.
   - Fallback if schema failures stop falling (check around step 20): one line in the system prompt describing the
     citation format. Not done, because it changes the prompt away from the held-out protocol.
5. **Bypassing the validator is not an option.** Patching it out would train on biased updates.

## Fitting RL on 2 GPUs

- **LoRA is not possible.** With LoRA, prime-rl ships only the adapter to vLLM, and
  `src/prime_rl/inference/vllm/models/inkling2/model.py` (`Inkling2ForCausalLM`) does not implement `SupportsLoRA`.
- **A full update with AdamW does not fit.** About 26B parameters × 16 bytes ≈ 400 GB.
- **What fits:** Sign-SGD (no optimizer state) with `offload = "full"`. The trainer GPU holds the BF16 weights
  (52.8 GB) plus activations. FP32 masters and gradients (2 × 97 GB) sit in CPU RAM, under the 377 GB limit. This is
  the optimizer/offload setup of `recipes/inkling-2-small` (tested in #4551).
- **First attempt ran out of memory.** Warm-up peaked at 119.2 GiB, then step 1's backward pass ran out at 136.7 GiB
  allocated. The warm-up uses random tokens, which route evenly across experts; real prompts route less evenly.
  **Fix:** turn activation offloading back on (the Inkling 2 Small recipe turns it off because of a flex-attention
  assertion; that assertion did not occur here) and set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  Peak is now 124–128 GiB, leaving ~12 GiB of headroom.
- The inference GPU serves the 52.8 GB model at TP=1. Weights are synced over NCCL after every step.

## Changes outside the repo (pod only)

| What | Detail |
|---|---|
| `gh` CLI | Installed from the GitHub release binary to `/usr/local/bin/gh` (v2.106.0). `apt` couldn't reach Ubuntu's mirrors at the time; that outage turned out to be temporary. |
| The two workspace folders | The bundle had been unzipped to `/workspace/workspace`, but its scripts use `/workspace/...`. It was copied up with `rsync -a /workspace/workspace/ /workspace/` (runbook step 1). **`/workspace/workspace` is a duplicate (6.8 GB) and can be deleted.** |
| `setup_scope_eval.sh` | Ran: poppler-utils, tesseract-ocr, `/workspace/venv-scope` with all 28 apps. |
| `scripts/install.sh` | Ran with **`SKIP_CLONE=1`**. Without it, the script clones upstream `prime-rl` and runs `uv sync` there instead of in the fork. It also installed `uv` 0.13.10 to `~/.local/bin`, the `prime` CLI, and the pre-commit hook. |
| Models in `/workspace/models/` | `Inkling-2-Mini` (19 GB release), `Inkling-2-Mini-BF16` (50 GB), `Inkling-2-Mini-scope-bf16` (53 GB, merged). |
| Climb bundles | `/workspace/scope_rl/no_tools_bundles/climb/ag-intake-classifier/` (45 cases). |
| Logs | `/workspace/logs/`: setup, install, `uv sync`, bundles, scorer, download, conversion, merge, evals, sweeps, RL dry runs, smoke tests. |
| Run outputs | `prime-rl-inkling2/outputs/` (git-ignored): step 4 evals, `scope-smoke` (incl. the 98 GB checkpoint). |
| Git setup | Repo-local identity `codemaster0407` with the GitHub no-reply email (no identity was configured on the pod). `gh auth setup-git` set gh as git's credential helper (global git config). |
| tmux | Session `rl`: window `infer` (step 4 server, stopped) and `smoke` (RL). |

## Runbook corrections

| Runbook says | Problem | Use instead |
|---|---|---|
| `bash scripts/install.sh` | Clones upstream `prime-rl` again and runs `uv sync` in that clone | `SKIP_CLONE=1 bash scripts/install.sh` |
| `PY=.venv/bin/python bash .../build_climb_bundles.sh` | Relative path breaks after the script's `cd` | Absolute path |
| `--vllm.tensor-parallel-size 4`, `G="… 2 … 2"` | Pod has 2 GPUs | TP=2 for eval, `gpu/2xh200.toml` for RL |
| Step 4 `uv run eval @ eval.toml` | No schema → ~90% `schema_error`, not comparable with held-out numbers | Add the `schema/<app>.eval.toml` overlay |
| "Compare with 88.9 strict" | 27-app average with tools | 85.4 strict / 93.4 soft (this app, with tools) |
| `--key-file /dev/null` | Crashed (empty key) | Works now (fixed in the sweep) |
| "Merge script not written yet" | — | `tools/merge_lora_into_inkling2_bf16.py` |

## Open items and caveats

- **Before the real run:** delete `outputs/scope-smoke/checkpoints/step_5` (98 GB). With 169 GB free, the final
  98 GB checkpoint of a 100-step run fits, but not two.
- **Format learning is the main risk.** Watch `fail_schema_error` around step 20. If it has stopped falling, add the
  citation-format line to the prompt.
- **Memory headroom is ~12 GiB.** A batch with unusual routing could still run out of memory. If so, lower
  `orchestrator.batch_size`.
- **Mismatch KL is low (≤0.007)**, so free-form train rollouts and the trainer agree. Keep an eye on it.
- **Held-out numbers carry ±2 cases of noise per run** (greedy vLLM is not bit-exact). Compare trends, not single
  evals.
- **W&B stays off** (`--no-monitors.wandb`) per the CLAUDE.md data rule.
- **Not addressed:** `test.py` from the earlier commit (the runbook suggests removing it); other apps (run
  `make_schema_overlays.py` and a sweep per app).
