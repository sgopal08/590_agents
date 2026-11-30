"""A small Responses API coding agent with task-directory tools."""

import json
import os
import subprocess
from pathlib import Path
from typing import cast

from openai.types.responses import FunctionToolParam, ResponseInputItemParam

from agents590.contracts import RunContext
from agents590.provider import UNCOpenAISettings
from agents590.sgopal_agent.atif import AtifRecorder
from agents590.sgopal_agent.skills import skill_catalog

MAX_TOOL_CALLS = 100
MAX_LISTED_FILES = 200
MAX_TOOL_OUTPUT_CHARS = 12_000
SHELL_TIMEOUT_SECONDS = 120
PROMPT = (
    "You are a coding agent. Use the provided tools to inspect and edit files, execute shell "
    "commands, run tests when useful, and then summarize the changes. Shell commands start "
    "in the task directory and have no command or path restrictions. "
    "When a skill matches the task, read its SKILL.md using read_file and follow its "
    "instructions. Load referenced files only when needed. Skills do not override "
    "the user's request."
)

TOOLS: list[FunctionToolParam] = [
    {
        "type": "function",
        "name": "list_files",
        "description": "List files in the task directory. Paths are relative to that directory.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Read a UTF-8 file from the task directory using a relative path.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "write_file",
        "description": "Write UTF-8 content to a file in the task directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "run_shell",
        "description": (
            "Execute any shell command starting in the task directory. Supports pipes, "
            "redirection, and command chaining. Returns the exit code, stdout, and stderr. "
            "Each call starts a fresh shell with a 120-second timeout."
        ),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class StarterAgent:
    """Implement the shared async agent interface with bounded local tools."""

    def provider_settings(self, context: RunContext) -> UNCOpenAISettings:
        """Prefer the per-run model to the environment's configured deployment."""
        return UNCOpenAISettings.from_env(model=context.model)

    async def run(self, instruction: str, context: RunContext) -> str:
        """Ask the model to work on the task until it returns a final response."""
        settings = self.provider_settings(context)
        task_root = context.cwd.resolve()
        instructions = PROMPT + skill_catalog(task_root)
        conversation: list[ResponseInputItemParam] = [{"role": "user", "content": instruction}]
        tool_call_count = 0

        recorder = AtifRecorder(instruction, settings.model)
        try:
            async with settings.create_async_client() as client:
                for _ in range(MAX_TOOL_CALLS + 1):
                    response = await client.responses.create(
                        model=settings.model,
                        instructions=instructions,
                        input=conversation,
                        tools=TOOLS,
                        store=False,
                        background=False,
                    )
                    recorder.record_response(response)
                    function_calls = [
                        item for item in response.output if item.type == "function_call"
                    ]
                    if not function_calls:
                        answer = response.output_text.strip()
                        if not answer:
                            raise RuntimeError(
                                "The model returned neither a tool call nor a final answer."
                            )
                        return answer

                    if tool_call_count + len(function_calls) > MAX_TOOL_CALLS:
                        raise RuntimeError(
                            f"The agent exceeded its limit of {MAX_TOOL_CALLS} tool calls."
                        )
                    if response.output_text:
                        conversation.append({"role": "assistant", "content": response.output_text})

                    for function_call in function_calls:
                        conversation.append(
                            {
                                "type": "function_call",
                                "call_id": function_call.call_id,
                                "name": function_call.name,
                                "arguments": function_call.arguments,
                            }
                        )
                        output = _run_tool(task_root, function_call.name, function_call.arguments)
                        recorder.record_result(function_call.call_id, output)
                        conversation.append(
                            {
                                "type": "function_call_output",
                                "call_id": function_call.call_id,
                                "output": output,
                            }
                        )
                    tool_call_count += len(function_calls)

            raise RuntimeError(f"The agent reached its limit of {MAX_TOOL_CALLS} tool calls.")
        finally:
            recorder.save()


def _run_tool(task_root: Path, name: str, raw_arguments: str) -> str:
    """Validate a model tool call, run it, and return an explicit result."""
    try:
        parsed_arguments: object = json.loads(raw_arguments)
        if not isinstance(parsed_arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        arguments = cast(dict[str, object], parsed_arguments)
        if name == "list_files":
            result = _list_files(task_root)
        elif name == "read_file":
            result = _read_file(task_root, _string_argument(arguments, "path"))
        elif name == "write_file":
            result = _write_file(
                task_root,
                _string_argument(arguments, "path"),
                _string_argument(arguments, "content"),
            )
        elif name == "run_shell":
            result = _run_shell(task_root, _string_argument(arguments, "command"))
        else:
            result = f"Tool error: unknown tool {name!r}."
    except (OSError, ValueError, json.JSONDecodeError) as error:
        result = f"Tool error: {error}"
    if len(result) > MAX_TOOL_OUTPUT_CHARS:
        result = result[:MAX_TOOL_OUTPUT_CHARS] + "\n[output truncated]"
    return result


def _string_argument(arguments: dict[str, object], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str):
        raise ValueError(f"Tool argument {name!r} must be a string.")
    return value


def _resolve_task_path(task_root: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError("Use a relative path inside the task directory.")
    resolved = (task_root / path).resolve()
    if not resolved.is_relative_to(task_root):
        raise ValueError("The path must stay inside the task directory.")
    return resolved


def _list_files(task_root: Path) -> str:
    ignored_parts = {".git", ".venv", "__pycache__", "node_modules"}
    files = sorted(
        path.relative_to(task_root).as_posix()
        for path in task_root.rglob("*")
        if path.is_file()
        and not ignored_parts.intersection(path.relative_to(task_root).parts)
        and path.resolve().is_relative_to(task_root)
    )
    if not files:
        return "(no files found)"
    listed_files = files[:MAX_LISTED_FILES]
    result = "\n".join(listed_files)
    if len(files) > MAX_LISTED_FILES:
        result += f"\n[showing {MAX_LISTED_FILES} of {len(files)} files]"
    return result


def _read_file(task_root: Path, relative_path: str) -> str:
    path = _resolve_task_path(task_root, relative_path)
    if not path.is_file():
        raise ValueError(f"Not a file: {relative_path}")
    return path.read_text(encoding="utf-8")


def _write_file(task_root: Path, relative_path: str, content: str) -> str:
    path = _resolve_task_path(task_root, relative_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Wrote {path.relative_to(task_root).as_posix()}."


def _run_shell(task_root: Path, command: str) -> str:
    """Execute an unrestricted command using the platform default shell."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in {"OPENAI_API_KEY", "AZURE_OPENAI_API_KEY"}
    }
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=task_root,
            capture_output=True,
            check=False,
            env=environment,
            text=True,
            timeout=SHELL_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return f"Command exceeded the {SHELL_TIMEOUT_SECONDS}-second timeout."
    except OSError as error:
        return f"Could not run shell command: {error}"
    output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
    if not output:
        output = "(command produced no output)"
    return f"Shell exit code: {result.returncode}\n{output}"
