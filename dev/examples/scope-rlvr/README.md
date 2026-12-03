# Running eval, SFT and RL on the Scope-a-thon apps

This folder works the same way as `dev/examples/wordle/`: one TOML file per job, each started with `uv run <job> @ <file>`.

| Job | Wordle | Scope-a-thon |
|---|---|---|
| Eval | `uv run eval @ dev/examples/wordle/eval.toml` | `uv run eval @ dev/examples/scope-rlvr/eval.toml` |
| SFT | `uv run sft @ dev/examples/wordle/sft.toml` | `uv run sft @ dev/examples/scope-rlvr/sft.toml` |
| RL | `uv run rl @ dev/examples/wordle/rl.toml` | `uv run rl @ dev/examples/scope-rlvr/rl.toml` |

Run all commands from the `prime-rl-inkling2/` folder on the GPU machine.

> **Status:** none of these three jobs has been run on GPUs yet. All three files load as valid prime-rl configs, and the
> environment, reward and data were tested on a Mac without a model. Before a long run, do a `--dry-run` and then a short run
> (`--max-steps 5`).

---

## What is different from Wordle

| | Wordle | Scope-a-thon |
|---|---|---|
| Where tasks come from | `env.taskset.id = "wordle"`: the game generates them | `env.taskset.id = "scope-rlvr"`: one task per case, read from `apps/<app>/data/` |
| What one task is | a game | one case: the app's instructions plus the case documents, answered once in JSON |
| Who scores it | the game engine | the app's own `finalize()` and `evaluate.score()` |
| Extra settings | none | `env.taskset.app`: which app; `env.taskset.split`: which cases (`train` / `dev` / `holdout`) |
| SFT data | a Hugging Face dataset name (`willcb/V3-wordle`) | a local folder of `.jsonl` files (`/workspace/scope_rl/sft_prime`) |
| Model | a public Qwen checkpoint | Inkling 2 Mini, so the renderer is `inkling-2` with `reasoning_effort = "none"` |

How a task is built, using a real case (`AG-07` from ag-intake-classifier):

```
system: <narration line> + apps/ag-intake-classifier/ag_intake_classifier/prompts/system.md + "No tools are available..."
user:   "Case AG-07. Read the faxed request ..., and return the structured answer."
        === DOCUMENT: auth_export.csv (pages=1) ===
        L1.1  auth_number,member_id,line_number,cpt_hcpcs,...
        === DOCUMENT: document_1.pdf (pages=1) ===
        L1.1  ...fax text with line ids...
model:  {"request_type": "Grievance – other", "received": "...", "evidence_cites": [...], ...}
reward: raw = score + 0.5*pass - 1.0*critical (- small penalties), or -1.5 if the reply is broken;
        then scaled to 0-1: (raw + 1.5) / 3, so broken = 0 and a perfect pass = 1
```

To see a full prompt without a GPU:
`python scripts/scope_rlvr/sweep_pass_rate.py --app ag-intake-classifier --dry-run`

---

## 0. One-time setup

```bash
cd prime-rl-inkling2
uv sync --all-extras                                   # prime-rl itself (what install.sh does)
uv pip install -e environments/scope_rlvr              # our environment
bash scripts/scope_rlvr/install_system_deps.sh         # poppler + tesseract (uv cannot install these)
```

Set up the data each environment needs, once per app you use:

```bash
# Case documents for climb (training) cases. The holdout ones already exist in data_download4/.
PY=/workspace/venv-scope/bin/python bash scripts/scope_rlvr/build_climb_bundles.sh ag-intake-classifier

# Check that the app's reward behaves: prints OK at the end
uv run python scripts/scope_rlvr/check_scorer.py --app ag-intake-classifier
```

Check that prime-rl can find the environment:
`uv run python -c "import scope_rlvr; print(scope_rlvr.ScopeTaskset)"`

The model: the configs use the merged Scope model at `/workspace/models/Inkling-2-Mini-scope-narrated-v1` (base model plus
Scope adapter, the same one used for the held-out evals). If it isn't there, build it with
`inkling_bundle/inkling_vllm_bundle/merged_model/` (see that folder's README).

---

## 1. Eval: `eval.toml`

Eval needs a model server running in a second terminal, just like Wordle:

```bash
# terminal 1: serve the model (keep it running)
uv run inference --vllm.model /workspace/models/Inkling-2-Mini-scope-narrated-v1

# terminal 2: run the eval
uv run eval @ dev/examples/scope-rlvr/eval.toml
```

It scores the dev cases (4) and the held-out cases (48) of ag-intake-classifier: one greedy answer each.

Useful changes on the command line, without editing the file:

```bash
uv run eval @ dev/examples/scope-rlvr/eval.toml -n 5                         # only the first 5 cases per source (smoke test)
uv run eval @ dev/examples/scope-rlvr/eval.toml -r 8 --sampling.temperature 1.0   # 8 samples per case: pass rate per case
uv run eval @ dev/examples/scope-rlvr/eval.toml -m <other model>             # another checkpoint (serve that one in terminal 1)
uv run eval @ dev/examples/scope-rlvr/eval.toml --env.taskset.app denial-triage   # another app (bundles + check_scorer first)
```

**Results:** `outputs/<run name>/`. `grep SUCCESS outputs/<run>/logs/latest/eval.log` prints one reward line per source.
Per-case details are in `monitors/file/` and in the dashboard (its URL is printed at startup). Our metrics appear next to
the reward: `pass`, `critical`, `failed`, `fail_invalid_json` / `fail_truncated` / `fail_bad_citation`, `extra_cites`, and
`field_<name>` (accuracy per answer field, e.g. `field_due_date`).

To eval a different app, copy the two `[[source]]` blocks and change `name` and `env.taskset.app`.

---

## 2. SFT: `sft.toml`

You already have the Scope SFT adapter, trained with the workspace notebook. This file redoes SFT inside prime-rl, on the
same teacher transcripts. Use it only if you want SFT and RL in one framework.

```bash
# once: convert the transcripts into a format the loader can read (writes /workspace/scope_rl/sft_prime/)
uv run python scripts/scope_rlvr/make_sft_dataset.py

uv run sft @ dev/examples/scope-rlvr/sft.toml --dry-run     # check
uv run sft @ dev/examples/scope-rlvr/sft.toml               # run
```

Why the conversion: the original `.jsonl` mixes 28 apps whose tool definitions have different shapes, and the dataset
loader stops partway through. The converter stores the tool definitions and tool-call arguments as text, which prime-rl reads back.

Compared with Wordle's `sft.toml`:
- `[[data.source]] dataset` is a local folder, not a Hugging Face name. `split = "train"` / `"validation"` picks the file.
- `[model.lora]` trains a LoRA adapter (r16/a32, as in the notebook), not the full model.
- `[val]` reports loss on the 119 validation transcripts. `[eval]` runs the RL environment on the dev cases every 50 steps,
  so you also see the real task score, not only loss.

Not checked yet: whether prime-rl's LoRA covers Inkling's expert layers the way the notebook did (`experts=True`).

---

## 3. RL: `rl.toml`

```bash
uv run rl @ dev/examples/scope-rlvr/rl.toml --dry-run    # writes the scripts and resolved configs, runs nothing
uv run rl @ dev/examples/scope-rlvr/rl.toml --max-steps 5 --run.name scope-smoke   # short real run
uv run rl @ dev/examples/scope-rlvr/rl.toml --run.name scope-ag-v1                 # full run
```

`uv run rl` starts the inference server, the orchestrator and the trainer itself: no separate server needed.

The parts of `rl.toml` that matter, compared with Wordle:

```toml
[orchestrator.train]
group_size = 8                     # 8 answers per case = one GRPO group

[[orchestrator.train.source]]
env.taskset.id = "scope-rlvr"
env.taskset.app = "ag-intake-classifier"
env.taskset.split = "train"        # 41 climb cases; dev and holdout are never trained on
# env.taskset.ids_file = "sweeps/ag-intake-classifier/keep.json"   # only the cases the model sometimes fails
curriculum = { gates = { zero_advantage = { type = "advantage_range" } } }   # drop groups with no signal

[[orchestrator.eval.source]]       # dev (every 10 steps) and holdout: watch both, train on neither
env.taskset.split = "holdout"
env.taskset.allow_holdout = true   # the environment refuses to load holdout without this
```

Reward weights are also in the file (`env.taskset.task.weights.*`), so you can change them without touching Python.

**Before the first real run:**
1. **Difficulty filter.** The SFT model trained on these cases, so it may pass most of them every time, which gives
   GRPO nothing to learn from. Serve the model, run
   `python scripts/scope_rlvr/sweep_pass_rate.py --app ag-intake-classifier --out sweeps/ag-intake-classifier`,
   and uncomment `ids_file`.
2. **Compute.** Add a `[deployment]` block (GPUs for training and for inference), as in Wordle's `rl.toml`.
3. **LoRA / rollout approach.** Still undecided: vLLM can't load LoRA on Inkling's experts. See the open items in the
   `rl.toml` header.

**Resume** after a stop: rerun with the same `--run.name` and add `--resume`.

---

## Command-line overrides (all three jobs)

Any field in a TOML can be set on the command line with dots. Command-line values win over the file:

```bash
--env.taskset.app denial-triage          # eval: the shared env block
--orchestrator.train.group-size 16       # rl
--data.batch-size 8                      # sft
--max-steps 5
--dry-run                                # check the config, write it to outputs/, don't run
```

## Files in this folder

| File | What it is |
|---|---|
| `eval.toml` | Score a served model on dev + holdout |
| `sft.toml` | SFT on the teacher transcripts (LoRA), with online eval |
| `rl.toml` | GRPO on one app's training cases, with dev + holdout eval |

Environment code: `environments/scope_rlvr/`. Helper scripts: `scripts/scope_rlvr/`.
