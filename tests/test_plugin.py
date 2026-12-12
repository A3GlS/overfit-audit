"""Validation tests for the Claude Code plugin manifests and skills."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import overfit_audit

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = REPO_ROOT / ".claude-plugin"
SKILLS_DIR = REPO_ROOT / "skills"

KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
FORBIDDEN_WORDS = ("claude", "anthropic")
PYTHON_BLOCK_RE = re.compile(r"```python\r?\n(.*?)```", re.DOTALL)


def parse_front_matter(text: str) -> dict[str, str]:
    """Parse simple YAML front matter without PyYAML (supports folded >- values)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("Missing opening YAML front matter delimiter '---'")

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError("Missing closing YAML front matter delimiter '---'")

    data: dict[str, str] = {}
    i = 1
    while i < end_idx:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if ":" not in line:
            raise ValueError(f"Malformed front matter line: {line!r}")
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if val in (">-", ">"):
            folded: list[str] = []
            i += 1
            while i < end_idx and (lines[i].startswith(" ") or lines[i].startswith("\t")):
                folded.append(lines[i].strip())
                i += 1
            data[key] = " ".join(folded)
        else:
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            data[key] = val
            i += 1
    return data


def _assert_valid_kebab_name(name: str) -> None:
    assert KEBAB_RE.match(name), f"Name must be kebab-case: {name!r}"
    lowered = name.lower()
    for word in FORBIDDEN_WORDS:
        assert word not in lowered, f"Name must not contain {word!r}: {name!r}"


def _skill_files() -> list[Path]:
    return sorted(SKILLS_DIR.glob("*/SKILL.md"))


def test_plugin_json() -> None:
    path = PLUGIN_DIR / "plugin.json"
    assert path.is_file(), f"Missing {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["name"] == "overfit-audit"
    _assert_valid_kebab_name(data["name"])
    assert data["version"] == overfit_audit.__version__
    assert isinstance(data["description"], str) and data["description"].strip()
    assert data["author"] == {
        "name": "javadzareei",
        "url": "https://github.com/javadzareei",
    }
    assert data["homepage"] == "https://github.com/javadzareei/overfit-audit"
    assert data["repository"] == "https://github.com/javadzareei/overfit-audit"
    assert data["license"] == "MIT"
    assert isinstance(data["keywords"], list) and len(data["keywords"]) > 0
    assert all(isinstance(k, str) and k.strip() for k in data["keywords"])
    for forbidden_key in ("hooks", "mcpServers"):
        assert forbidden_key not in data


def test_marketplace_json() -> None:
    path = PLUGIN_DIR / "marketplace.json"
    assert path.is_file(), f"Missing {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["name"] == "overfit-audit"
    _assert_valid_kebab_name(data["name"])
    assert data["owner"] == {"name": "javadzareei"}

    plugins = data["plugins"]
    assert isinstance(plugins, list) and len(plugins) == 1
    entry = plugins[0]
    assert entry["name"] == "overfit-audit"
    assert entry["source"] == "./"
    assert isinstance(entry["description"], str) and entry["description"].strip()
    assert entry["category"] == "development"


def test_skills_front_matter() -> None:
    skill_files = _skill_files()
    assert skill_files, "No skills/*/SKILL.md files found"

    for skill_file in skill_files:
        folder_name = skill_file.parent.name
        _assert_valid_kebab_name(folder_name)

        meta = parse_front_matter(skill_file.read_text(encoding="utf-8"))
        assert meta.get("name") == folder_name, (
            f"{skill_file}: front matter name {meta.get('name')!r} != folder {folder_name!r}"
        )
        description = meta.get("description", "")
        assert description.strip(), f"{skill_file}: description must not be empty"
        assert len(description) <= 1024, (
            f"{skill_file}: description length {len(description)} > 1024"
        )


def test_skills_python_blocks_execute() -> None:
    skill_files = _skill_files()
    assert skill_files, "No skills/*/SKILL.md files found"

    start = time.monotonic()
    total_blocks = 0

    for skill_file in skill_files:
        text = skill_file.read_text(encoding="utf-8")
        blocks = PYTHON_BLOCK_RE.findall(text)
        assert len(blocks) == 1, (
            f"{skill_file}: expected exactly 1 fenced python block, found {len(blocks)}"
        )
        for code in blocks:
            namespace: dict[str, object] = {}
            exec(compile(code, str(skill_file), "exec"), namespace)
            total_blocks += 1

    elapsed = time.monotonic() - start
    assert total_blocks >= 1
    assert elapsed < 20.0, f"Skill python blocks took {elapsed:.2f}s (limit 20s)"
