"""Per-rollout MCP tool server: one case's locked app tools, served as the app's own agent sees them.

The evaluation harness (workspace/scope_sft/eval/run_app.py) runs each app's OpenAI Agents SDK agent with
tools=build_tools(case). This server calls the same build_tools(case) and exposes every FunctionTool unchanged:

  name         the tool's own name, no server prefix (TOOL_PREFIX = None), e.g. read_document
  description  the tool's own description
  parameters   the tool's own params_json_schema (strict schema, as the Agents SDK sends it). These are the
               exact schemas in the SFT rows: checked for all 26 tool-using apps (names, schemas, descriptions)
  call         FunctionTool.on_invoke_tool(ctx, <arguments JSON>), the Agents SDK entry point. Argument
               validation and the error text a failed call returns are the app's / SDK's own
  view_page    returns NOTICE instead of an image, exactly as run_app.py does (the model reads text only)

MCP's own argument validation is bypassed so the arguments reach the app as the model wrote them (MCP would build a
pydantic model from the wrapper's signature and drop or coerce fields).

Started by verifiers as `python -m scope_harness.toolset`, one process per rollout (each case has its own tools, and
some tools keep per-case state). Per-rollout setup: setup_task(task_data) -> register(mcp).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

# Copied verbatim from workspace/scope_sft/eval/run_app.py (and the SFT rows' replacement for page images).
NOTICE = "[page image not available: this model reads text only. Use the read_document text for this page.]"


def patch_page_images() -> None:
    """Replace agents.ToolOutputImage with the text notice, as run_app.py does. Must run before any app module is
    imported: charge-validation imports ToolOutputImage at module level, the other apps inside view_page."""
    import agents

    agents.ToolOutputImage = lambda *a, **k: NOTICE


# At import, before anything can import an app module (the taskset imports this module too).
patch_page_images()


def case_tools(app: str, case_id: str, workspace: str) -> list:
    """The locked tools for one case: the app's own build_tools(case) (tools.py, or finalize.py for primary-dx-check,
    records-request-packet and um-denial-precheck, as each agent.py does)."""
    import importlib

    from scope_rlvr.apps import Paths, load_app

    a = load_app(app, str(Paths(Path(workspace)).apps_root))
    for sub in ("tools", "finalize"):
        if (a.dir / a.pkg / f"{sub}.py").exists():
            mod = importlib.import_module(f"{a.pkg}.{sub}")
            if hasattr(mod, "build_tools"):
                return list(mod.build_tools(a.cases[case_id]))
    raise RuntimeError(f"{app}: no build_tools in tools.py or finalize.py")


def _caller(tool) -> Any:
    """An MCP handler that forwards the raw arguments to the FunctionTool, as the Agents SDK runner does."""

    async def call(**kwargs: Any):
        from agents.tool_context import ToolContext

        raw = json.dumps(kwargs, ensure_ascii=False)
        ctx = ToolContext(context=None, tool_name=tool.name, tool_call_id="mcp", tool_arguments=raw)
        out = await tool.on_invoke_tool(ctx, raw)
        return out if isinstance(out, str) else str(out)

    call.__name__ = tool.name
    return call


def _passthrough(args: dict[str, Any]) -> dict[str, Any]:
    return dict(args)


class ScopeToolset(vf.Toolset[vf.ToolsetConfig]):
    TOOL_PREFIX = None  # bare tool names, as in the app harness and the SFT rows

    async def setup_task(self, task) -> None:
        """task is the rollout's ScopeHarnessTaskData (app, case_id, workspace)."""
        patch_page_images()
        self.tools = case_tools(task.app, task.case_id, task.workspace)

    def register(self, mcp: MCPServer) -> None:
        for tool in getattr(self, "tools", []):
            mcp.add_tool(_caller(tool), name=tool.name, description=tool.description, structured_output=False)
            info = mcp._tool_manager.get_tool(tool.name)
            info.parameters = dict(tool.params_json_schema)  # advertised as the tool's input_schema
            object.__setattr__(info.fn_metadata, "validate_arguments", _passthrough)


if __name__ == "__main__":
    ScopeToolset.run()
