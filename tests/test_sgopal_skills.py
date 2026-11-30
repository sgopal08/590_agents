"""Test local skill metadata discovery without model requests."""

from pathlib import Path

import pytest

from agents590.sgopal_agent.skills import skill_catalog


def test_skill_catalog_metadata_only(tmp_path: Path) -> None:
    for name in ("z-last", "a-first"):
        folder = tmp_path / "skills" / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: >-\n  Format records:\n  preserve identifiers.\n"
            "---\nBODY_ONLY_SENTINEL\n"
        )
    catalog = skill_catalog(tmp_path)
    assert '"description": "Format records: preserve identifiers."' in catalog
    assert '"path": "skills/a-first/SKILL.md"' in catalog
    assert catalog.index("a-first") < catalog.index("z-last")
    assert "BODY_ONLY_SENTINEL" not in catalog


def test_missing_skills_directory(tmp_path: Path) -> None:
    assert skill_catalog(tmp_path) == ""


@pytest.mark.parametrize(
    "content",
    [
        "No frontmatter",
        "---\nname: unfinished",
        "---\n[broken\n---",
        "---\n- item\n---",
        "---\nname: missing-description\n---",
        '---\nname: ""\ndescription: fine\n---',
        "---\nname: 123\ndescription: fine\n---",
        "---\nname: fine\ndescription: false\n---",
    ],
)
def test_malformed_skill_skipped(tmp_path: Path, content: str) -> None:
    folder = tmp_path / "skills" / "invalid"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(content)
    assert skill_catalog(tmp_path) == ""


def test_unreadable_skill_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "skills" / "unreadable"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").touch()

    def denied(self: Path, **kwargs: object) -> str:
        raise PermissionError("unreadable")

    monkeypatch.setattr(Path, "read_text", denied)
    assert skill_catalog(tmp_path) == ""


def test_outside_symlink_and_nested_skills_skipped(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    folder = workspace / "skills" / "outside"
    folder.mkdir(parents=True)
    outside = tmp_path / "SKILL.md"
    outside.write_text("---\nname: outside\ndescription: Outside\n---\n")
    (folder / "SKILL.md").symlink_to(outside)
    nested = workspace / "skills" / "nested" / "deeper"
    nested.mkdir(parents=True)
    (nested / "SKILL.md").write_text(outside.read_text())
    assert skill_catalog(workspace) == ""
