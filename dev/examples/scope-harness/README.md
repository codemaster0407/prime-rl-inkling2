# scope-harness: RL on the Scope-a-thon apps with their tools

`scope-rlvr` trained a single-turn, no-tools task (all case documents pasted into the prompt). The apps are evaluated
in their own agent harness, multi-turn with tools, and the RL gains did not transfer there (run `scope-all-lora-v1`:
88.0% before and after RL in the harness). `scope-harness` trains in the harness setting instead.

| | scope-rlvr | scope-harness |
|---|---|---|
| Turns | 1 | until a reply without tool calls (cap `task.max_turns`, default 16; teacher max 7) |
| System prompt | narration + instructions + "No tools are available…" (+ schema) | narration + instructions (as `run_app.py NARRATE=1` and the SFT rows) |
| User prompt | user_prompt + every document | the app's `user_prompt(case)` only |
| Tools | none | the app's own `build_tools(case)`, served over MCP by `scope_harness.toolset` |
| Reward | `scope_rlvr.reward.evaluate_reply` on the reply | the same function on the final reply; a rollout still calling tools at the end is a failed run (`no_final_answer`) |

## What was checked (no GPU)
- Prompts: system and user messages identical to the SFT rows for all 27 apps with teacher rows.
- Tools: names, descriptions and parameter schemas the model sees identical to the SFT rows' tools (26 tool-using apps).
- Tool results: replaying a teacher transcript per app through the tool server gives the SFT rows' tool messages exactly
  (`view_page` returns the same text notice as `run_app.py`).
- Reward: the teacher's final answers score as passes (reward 0.985–1.0).
- End to end through `vf-run` (null harness, one MCP server subprocess per rollout, mock model replaying teacher
  turns): the episodes run and score; turn/tool metrics are recorded.

## Cases (app = "all")
23 apps: all except pos-rate-mismatch (wrong answer key) and the 4 saturated apps. denial-notice-compliance is back in:
it was excluded from scope-rlvr only because its pasted documents did not fit the context. train 1,149 / dev 100 /
holdout 773. The task order interleaves the apps so every batch mixes them.

## Metrics
Next to the reward: `pass`, `score`, `critical`, `failed`, `fail_*` (incl. `fail_no_final_answer`), `field_*`, and
`turns`, `tool_calls`, `tool_errors` (calls the tool rejected), `tool_outputs_truncated` (results over the harness's
20,000-byte cap; the largest teacher tool result is 15.6 KB).

## Setup
```bash
uv pip install -e environments/scope_rlvr -e environments/scope_harness
bash scripts/scope_rlvr/install_system_deps.sh       # poppler + tesseract
uv run eval @ dev/examples/scope-harness/eval.toml -n 5
```
No climb bundles are needed: the tools read the case files directly.

## Not the same as the app harness
- The app harness enforces the answer schema on the final reply (`responses_proxy.py` re-asks with the schema when the
  free reply is not valid JSON). Here an invalid final reply is a failed run, so RL pushes toward valid free JSON, which
  the proxy then passes through unchanged.
- The harness runs a turn's tool calls one after another; the Agents SDK may run them in parallel. Results are the same
  (the tools are reads).
