"""The app's answer schema as a vLLM structured-output constraint.

The held-out runs (workspace/scope_sft/eval: run_app.py NO_TOOLS=1 through responses_proxy.py) decode the final
answer under the app's JSON schema: the Agents SDK sends output_type as a strict json_schema, and with no tools in
the request the proxy forwards it to vLLM, which constrains the whole generation. Without it the model invents its
own citation shape (e.g. {"document", "line_ids"} instead of {"document", "start_line", "end_line"}) and nearly
every run fails as schema_error (2026-12-01: 46/52 on ag-intake-classifier dev+holdout).

structured_outputs = {"json": <schema>} is accepted both by vLLM's /v1/chat/completions (eval rollouts, sweep) and
as a SamplingParams field on prime-rl's token endpoint /inference/v1/generate (RL train rollouts via the renderer),
so the same extra_body works on every path.
"""

from __future__ import annotations

from agents import AgentOutputSchema

from scope_rlvr.apps import App


def answer_schema(app: App) -> dict:
    """The strict JSON schema the Agents SDK sends for the app's OutputModel."""
    out = AgentOutputSchema(app.output_model)
    assert out.is_strict_json_schema(), f"{app.name}: OutputModel is not a strict JSON schema"
    return out.json_schema()


def structured_outputs(app: App) -> dict:
    """extra_body entry that constrains decoding to the app's answer schema."""
    return {"json": answer_schema(app)}
