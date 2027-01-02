"""Loads skills: written guides that tell an agent how to do a task well.

An agent first sees only a skill's name and description. It reads the full guide with the
read_skill tool when it needs it, which keeps prompts short.
"""

from dataclasses import dataclass

import yaml
from langchain_core.tools import BaseTool, tool

from research_team.config import PROJECT_FOLDER
from research_team.fingerprint import make_fingerprint

SKILLS_FOLDER = PROJECT_FOLDER / "skills"

SKILL_FOR_AGENT = {
    "document_researcher": "read-financial-report",
    "verifier": "verify-claims",
}


@dataclass
class Skill:
    name: str
    description: str
    version: str
    guide: str

    def describe_version(self) -> str:
        """Return the name, version and fingerprint, such as "verify-claims 1.1 (3f9a2c7b)"."""
        fingerprint = make_fingerprint(self.description, self.guide)
        return f"{self.name} {self.version} ({fingerprint})"


def get_skill(agent_name: str) -> Skill | None:
    """Return the agent's skill, or None if it has none."""
    skill_name = SKILL_FOR_AGENT.get(agent_name)
    if skill_name is None:
        return None

    # The file starts with settings between two "---" lines. The guide comes after them.
    text = (SKILLS_FOLDER / skill_name / "SKILL.md").read_text(encoding="utf-8")
    _, settings_text, guide = text.split("---\n", 2)
    settings = yaml.safe_load(settings_text)
    return Skill(settings["name"], settings["description"], settings["version"], guide.strip())


def make_skill_tool(skill: Skill) -> BaseTool:
    @tool
    def read_skill() -> str:
        """Read the full guide of your skill."""
        return skill.guide

    return read_skill
