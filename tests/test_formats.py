"""Checks what Gemini receives when an agent has to fill in a format."""

import json

import pytest
from langchain.agents.structured_output import OutputToolBinding, ToolStrategy
from langchain_google_genai._function_utils import convert_to_genai_function_declarations

from research_team.team.formats import Draft, Findings, Plan, Review


def find_choices(schema, field=""):
    """Return every field that has a fixed list of choices, with those choices."""
    found = {}
    if isinstance(schema, list):
        for item in schema:
            found |= find_choices(item, field)
    elif isinstance(schema, dict):
        if "enum" in schema:
            found[field] = set(schema["enum"])
        for name, value in schema.items():
            # Lists and alternatives ("items", "anyOf") belong to the field around them.
            found |= find_choices(value, field if name in ("items", "anyOf") else name)
    return found


@pytest.mark.parametrize("output_format", [Plan, Findings, Draft, Review])
def test_gemini_sees_the_choices_of_every_field(output_format):
    tool = OutputToolBinding.from_schema_spec(ToolStrategy(output_format).schema_specs[0]).tool
    [declarations] = convert_to_genai_function_declarations([tool])
    sent = json.loads(declarations.model_dump_json(exclude_none=True))

    expected = find_choices(output_format.model_json_schema())
    assert expected
    assert find_choices(sent) == expected
