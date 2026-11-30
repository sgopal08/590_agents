"""Discover project skills without loading their full instructions into context."""

import json
from pathlib import Path
from typing import cast

import yaml


def skill_catalog(task_root: Path) -> str:
    """List valid metadata from skills/<name>/SKILL.md inside the workspace."""
    root = task_root.resolve()
    entries: list[dict[str, str]] = []
    for path in sorted((root / "skills").glob("*/SKILL.md")):
        if not path.resolve().is_relative_to(root):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            if not lines or lines[0].strip() != "---":
                continue
            end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
            metadata: object = yaml.safe_load("\n".join(lines[1:end]))
        except (OSError, UnicodeError, StopIteration, yaml.YAMLError):
            continue
        if not isinstance(metadata, dict):
            continue
        fields = cast(dict[str, object], metadata)
        name = fields.get("name")
        description = fields.get("description")
        if not isinstance(name, str) or not name.strip():
            continue
        if not isinstance(description, str) or not description.strip():
            continue
        entries.append(
            {
                "name": name.strip(),
                "description": description.strip(),
                "path": path.relative_to(root).as_posix(),
            }
        )
    if not entries:
        return ""
    return "\n\nAvailable skills (project metadata):\n" + json.dumps(entries, indent=2)
