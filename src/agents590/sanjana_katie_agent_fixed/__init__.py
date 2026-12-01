"""Coding agent with a fixed lead, planner, and reviewer."""

from agents590.collaboration import run_team
from agents590.contracts import RunContext


class FixedAgent:
    async def run(self, instruction: str, context: RunContext) -> str:
        return await run_team(instruction, context, adaptive=False, max_agents=3)
