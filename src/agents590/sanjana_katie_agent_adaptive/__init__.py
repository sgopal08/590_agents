"""Coding agent that recruits collaborators on demand."""

import os

from agents590.collaboration import run_team
from agents590.contracts import RunContext


class AdaptiveAgent:
    async def run(self, instruction: str, context: RunContext) -> str:
        try:
            max_agents = int(os.environ.get("AGENTS590_MAX_AGENTS", "3"))
        except ValueError as error:
            raise ValueError("AGENTS590_MAX_AGENTS must be a positive integer.") from error
        if max_agents < 1:
            raise ValueError("AGENTS590_MAX_AGENTS must be a positive integer.")
        return await run_team(instruction, context, adaptive=True, max_agents=max_agents)
