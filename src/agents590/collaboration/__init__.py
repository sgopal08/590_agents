"""Shared execution for the fixed and adaptive coding teams."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from openai.types.responses import FunctionToolParam

from agents590.contracts import RunContext
from agents590.provider import UNCOpenAISettings
from agents590.sgopal_agent import (
    PROMPT,
    TOOLS,
    CallBudget,
    CodingSession,
    run_tool,
    user_message,
)
from agents590.sgopal_agent.atif import AtifRecorder
from agents590.sgopal_agent.skills import skill_catalog

READ_TOOLS = [tool for tool in TOOLS if tool["name"] in {"list_files", "read_file"}]
READ_TOOL_NAMES = {tool["name"] for tool in READ_TOOLS}
DELEGATE: FunctionToolParam = {
    "type": "function",
    "name": "delegate",
    "description": "Ask a fresh read-only collaborator to investigate a specific assignment.",
    "parameters": {
        "type": "object",
        "properties": {"role": {"type": "string"}, "assignment": {"type": "string"}},
        "required": ["role", "assignment"],
        "additionalProperties": False,
    },
    "strict": True,
}
PLAN = "Inspect the repository and propose an approach, relevant files, and checks before edits."
REVIEW = (
    "Inspect the current implementation for missed requirements and regressions. "
    "Report actionable findings with file references and suggested checks."
)


@dataclass
class Team:
    session: CodingSession
    root: Path
    instruction: str
    skills: str
    max_agents: int
    collaborators: list[dict[str, str]] = field(default_factory=list[dict[str, str]])

    async def work(self, name: str, arguments: str) -> str:
        return run_tool(self.root, name, arguments)

    async def inspect(self, name: str, arguments: str) -> str:
        if name not in READ_TOOL_NAMES:
            return f"Tool error: {name!r} is unavailable to collaborators."
        return await self.work(name, arguments)

    async def recruit(self, role: str, assignment: str) -> str:
        if len(self.collaborators) >= self.max_agents - 1:
            return f"Delegation denied: trial has reached its {self.max_agents}-agent limit."

        session_id = f"collaborator-{len(self.collaborators) + 1}"
        entry = {"session_id": session_id, "role": role, "assignment": assignment}
        self.collaborators.append(entry)
        findings = await self.session.run(
            "You are a read-only coding collaborator. Inspect the workspace and return concise "
            "findings with file references. The lead implements changes and runs checks."
            + self.skills,
            user_message(f"Task:\n{self.instruction}\n\nRole: {role}\nAssignment: {assignment}"),
            READ_TOOLS,
            self.inspect,
            session_id=session_id,
            role=role,
        )
        entry["findings"] = findings
        return findings

    async def delegate_or_work(self, name: str, arguments: str) -> str:
        if name != "delegate":
            return await self.work(name, arguments)
        try:
            request: object = json.loads(arguments)
        except ValueError:
            return "Tool error: delegation arguments must be valid JSON."
        if not isinstance(request, dict):
            return "Tool error: delegation requires a role and assignment."
        fields = cast(dict[str, object], request)
        role = fields.get("role")
        assignment = fields.get("assignment")
        if not isinstance(role, str) or not isinstance(assignment, str):
            return "Tool error: role and assignment must be strings."
        if not role.strip() or not assignment.strip():
            return "Tool error: role and assignment must be nonempty."
        return await self.recruit(role.strip(), assignment.strip())

    async def fixed(self) -> str:
        plan = await self.recruit("planner", PLAN)
        prompt = PROMPT + "\nYou are the lead of a coding team.\n" + self.skills
        conversation = user_message(f"{self.instruction}\n\nPlanner findings:\n{plan}")
        await self.session.run(
            prompt, conversation, TOOLS, self.work, session_id="lead", role="lead"
        )
        findings = await self.recruit("reviewer", REVIEW)
        conversation.extend(
            user_message(
                f"Reviewer findings:\n{findings}\n\nAddress relevant findings, "
                "run final checks, and summarize the result."
            )
        )
        return await self.session.run(
            prompt, conversation, TOOLS, self.work, session_id="lead", role="lead"
        )

    async def adaptive(self) -> str:
        prompt = (
            PROMPT
            + f"\nYou may recruit up to {self.max_agents - 1} read-only collaborators total. "
            "A planner before edits or reviewer after edits may help. You choose the roles, "
            "assignments, and timing. You may use custom roles, repeat roles for distinct "
            "assignments, or finish solo. You own the final edits and checks.\n" + self.skills
        )
        return await self.session.run(
            prompt,
            user_message(self.instruction),
            [*TOOLS, DELEGATE],
            self.delegate_or_work,
            session_id="lead",
            role="lead",
        )


async def run_team(
    instruction: str, context: RunContext, *, adaptive: bool, max_agents: int
) -> str:
    settings = UNCOpenAISettings.from_env(model=context.model)
    root = context.cwd.resolve()
    variant = "adaptive" if adaptive else "fixed"
    recorder = AtifRecorder(
        instruction, settings.model, agent_name=f"sanjana_katie_agent_{variant}"
    )
    try:
        async with settings.create_async_client() as client:
            session = CodingSession(client, settings.model, recorder, CallBudget())
            team = Team(session, root, instruction, skill_catalog(root), max_agents)
            recorder.document["extra"] = {
                "max_agents": max_agents,
                "collaborators": team.collaborators,
            }
            try:
                return await (team.adaptive() if adaptive else team.fixed())
            finally:
                recorder.document["extra"]["team_size"] = 1 + len(team.collaborators)
    finally:
        recorder.save()
