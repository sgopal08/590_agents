"""Small, optional ATIF recording for the existing agent loop."""

import json
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from openai.types.responses import Response


class AtifRecorder:
    """Collect one step per response and save once when the run finishes."""

    def __init__(self, instruction: str, model: str, *, agent_name: str = "sgopal_agent") -> None:
        destination = os.environ.get("AGENTS590_ATIF_PATH")
        self.path = Path(destination) if destination else None
        self.steps: list[dict[str, Any]] = [
            {"step_id": 1, "source": "user", "message": instruction}
        ]
        self.totals: dict[str, int] = {}
        self.document: dict[str, Any] = {
            "schema_version": "ATIF-v1.6",
            "session_id": str(uuid4()),
            "agent": {"name": agent_name, "version": "0.1.0", "model_name": model},
            "steps": self.steps,
            "final_metrics": self.totals,
        }

    def record_response(
        self, response: Response, *, session_id: str | None = None, role: str | None = None
    ) -> int:
        """Record public response text, function calls, and reported usage only."""
        if self.path is None:
            return 0
        step: dict[str, Any] = {
            "step_id": len(self.steps) + 1,
            "source": "agent",
            "message": response.output_text,
        }
        if session_id is not None:
            step["extra"] = {"session_id": session_id, "role": role}
        calls: list[dict[str, Any]] = []
        for item in response.output:
            if item.type != "function_call":
                continue
            try:
                arguments = json.loads(item.arguments)
            except ValueError:
                arguments = {}
            # Invalid arguments still reach the existing tool's error handler.
            if not isinstance(arguments, dict):
                arguments = {}
            calls.append(
                {
                    "tool_call_id": item.call_id,
                    "function_name": item.name,
                    "arguments": arguments,
                }
            )
        if calls:
            step["tool_calls"] = calls
            step["observation"] = {"results": []}
        usage = getattr(response, "usage", None)
        if usage is not None:
            details = getattr(usage, "input_tokens_details", None)
            values = {
                "prompt_tokens": getattr(usage, "input_tokens", None),
                "completion_tokens": getattr(usage, "output_tokens", None),
                "cached_tokens": getattr(details, "cached_tokens", None),
            }
            metrics = {key: value for key, value in values.items() if value is not None}
            if metrics:
                step["metrics"] = metrics
                for key, value in metrics.items():
                    total_key = "total_" + key
                    self.totals[total_key] = self.totals.get(total_key, 0) + value
        self.steps.append(step)
        return len(self.steps)

    def record_result(self, call_id: str, output: str, *, step_id: int) -> None:
        """Attach the exact tool output to the response that requested it."""
        if self.path is not None:
            self.steps[step_id - 1]["observation"]["results"].append(
                {"source_call_id": call_id, "content": output}
            )

    def save(self) -> None:
        """Keep file errors from changing the agent's result or exception."""
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.document, indent=2) + "\n", encoding="utf-8")
        except (OSError, UnicodeError, ValueError):
            print("Warning: could not write ATIF trajectory.", file=sys.stderr)
