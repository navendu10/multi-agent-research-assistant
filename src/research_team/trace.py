"""Shows everything that happened in one run, in order."""

from dataclasses import dataclass

from research_team.config import Settings
from research_team.run_log import RunLog


def describe_run(settings: Settings, run_id: str) -> str | None:
    """Return the trace as text, or None if the run does not exist."""
    run = RunLog(settings.database_url, run_id).read()
    if run is None:
        return None

    lines = [
        f"Question:      {run['question']}",
        f"Status:        {run['status']}",
        f"Version:       {run['version']}",
        f"Model:         {run['model']}",
        f"Search:        {run['search']}",
        f"Instructions:  {run['instructions_version']}",
        f"Skills:        {run['skills']}",
    ]
    for approval in run["approvals"]:
        when = approval["decided_at"].astimezone().strftime("%Y-%m-%d %H:%M:%S")
        comment = f": {approval['comment']}" if approval["comment"] else ""
        lines.append(f"Plan decision: {approval['decision']}{comment}")
        lines.append(f"               by {approval['decided_by']} at {when}")

    lines += ["", "Steps"]
    for step in run["run_steps"]:
        when = step["happened_at"].astimezone().strftime("%H:%M:%S")
        lines.append(f"{when}  {step['agent']:<20} {step['kind']:<13} {step['detail']}")

    lines += ["", f"{'Agent':<20} {'Tokens in':>10} {'Tokens out':>10} {'Seconds':>8} {'Cost':>10}"]
    agents = list(dict.fromkeys(step["agent"] for step in run["run_steps"]))
    for agent in agents:
        steps = [step for step in run["run_steps"] if step["agent"] == agent]
        lines.append(describe_usage(agent, steps, settings))
    lines.append(describe_usage("Total", run["run_steps"], settings))
    lines += ["", "Answer", run["answer"] or "No answer yet."]
    return "\n".join(lines)


@dataclass
class Usage:
    tokens_in: int
    tokens_out: int
    seconds: float
    cost: float | None  # In US dollars. None if the prices are not in the settings.


def add_up_usage(steps: list[dict], settings: Settings) -> Usage:
    tokens_in = sum(step["input_tokens"] for step in steps)
    tokens_out = sum(step["output_tokens"] for step in steps)
    seconds = sum(step["seconds"] for step in steps)

    if settings.input_token_price is None or settings.output_token_price is None:
        cost = None
    else:
        dollars = tokens_in * settings.input_token_price + tokens_out * settings.output_token_price
        cost = dollars / 1_000_000
    return Usage(tokens_in, tokens_out, seconds, cost)


def format_cost(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:.4f}"


def describe_usage(name: str, steps: list[dict], settings: Settings) -> str:
    usage = add_up_usage(steps, settings)
    return (
        f"{name:<20} {usage.tokens_in:>10,} {usage.tokens_out:>10,} {usage.seconds:>8.1f}"
        f" {format_cost(usage.cost):>10}"
    )
