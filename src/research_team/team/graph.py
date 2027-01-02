"""The path a question takes through the team.

    plan -> approve -> research (tasks in parallel) -> write -> verify -> finish
      ^                                                 ^          |
      |                                                 +--wording-+
      +-------------------- evidence missing ----------------------+

LangGraph saves the state after every step, so a stopped run can continue where it was.
"""

import json
import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send, interrupt

from research_team.run_log import TokenLimitReached
from research_team.team.agents import AgentRunner, SearchLimit
from research_team.team.answer import NOT_FOUND, write_answer
from research_team.team.checks import (
    check_draft,
    find_figure_page,
    find_left_out_tasks,
    find_rejected_evidence,
    is_task_answered,
    read_surrounding_text,
)
from research_team.team.formats import (
    AnsweredPart,
    Draft,
    Evidence,
    Findings,
    Plan,
    Problem,
    Review,
    Task,
)

MAXIMUM_REWORK_ROUNDS = 2
EMPTY_DRAFT = Problem(
    statement_number=0,
    kind="wording",
    reason="The draft is empty although there is evidence. Answer the parts it covers, and list "
    "the rest as missing. Leave the draft empty only if none of the evidence helps.",
)


class TeamState(TypedDict, total=False):
    """What the agents share. Each step returns only the parts it changes."""

    question: str
    tasks: list[Task]
    tasks_planned: int  # In all rounds. Used to give every task its own number.
    approved_tasks: dict[int, str]  # The number and instruction of each task in the first plan.
    decision: str  # approve, change or reject
    requested_change: str
    evidence: Annotated[list[Evidence], operator.add]  # New evidence is added to the old.
    unfinished: Annotated[list[int], operator.add]  # Tasks that reached a limit.
    draft: Draft
    problems: list[Problem]
    failed_checks: int
    answer: str


class ResearchRequest(TypedDict):
    """What one research task receives."""

    task_number: int
    task: Task


class ResearchTeam:
    def __init__(self, runner: AgentRunner) -> None:
        self.runner = runner
        self.log = runner.log

    def build(self, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
        graph = StateGraph(TeamState)
        graph.add_node("plan", self.plan)
        graph.add_node("approve", self.approve)
        graph.add_node("research", self.research)
        graph.add_node("write", self.write)
        graph.add_node("verify", self.verify)
        graph.add_node("finish", self.finish)

        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", self.after_plan, ["approve", "research"])
        graph.add_conditional_edges("approve", self.after_approval, ["plan", "research", "finish"])
        graph.add_edge("research", "write")
        graph.add_edge("write", "verify")
        graph.add_conditional_edges("verify", self.after_verify, ["plan", "write", "finish"])
        graph.add_edge("finish", END)
        return graph.compile(checkpointer=checkpointer)

    # The steps

    def plan(self, state: TeamState) -> TeamState:
        request = state["question"]
        if state.get("requested_change"):
            request += f"\n\nYour earlier plan:\n{to_json(state['tasks'])}"
            request += f"\n\nThe user wants this change: {state['requested_change']}"
        if state.get("problems"):
            request += f"\n\nEvidence so far:\n{to_json(state.get('evidence', []))}"
            request += f"\n\nProblems to fix:\n{describe_problems(state)}"

        plan = self.runner.run("supervisor", request, Plan)
        for task in plan.tasks:
            self.log.add_step("supervisor", "task", f"{task.agent}: {task.instruction}")
        self.log.add_step("supervisor", "hand-off", f"{len(plan.tasks)} tasks planned")

        tasks_planned = state.get("tasks_planned", 0)
        update: TeamState = {
            "tasks": plan.tasks,
            "tasks_planned": tasks_planned + len(plan.tasks),
        }
        if not state.get("problems"):
            # Later plans only fix problems. The answer must cover the plan the user approved.
            instructions = [task.instruction for task in plan.tasks]
            update["approved_tasks"] = dict(enumerate(instructions, start=tasks_planned + 1))
        return update

    def approve(self, state: TeamState) -> TeamState:
        """Stop until a person decides. interrupt() returns that decision."""
        answer = interrupt([task.model_dump() for task in state["tasks"]])
        self.log.add_approval(answer["decision"], answer["comment"], answer["decided_by"])
        return {"decision": answer["decision"], "requested_change": answer["comment"]}

    def research(self, request: ResearchRequest) -> TeamState:
        number, agent = request["task_number"], request["task"].agent
        evidence: list[Evidence] = []
        unfinished = []
        try:
            self.gather_evidence(request, evidence)
        except (TokenLimitReached, GraphRecursionError) as error:
            # Keep what was found, so that the user still gets a partial answer.
            self.log.add_step(agent, "not finished", f"task {number}: {error}")
            unfinished = [number]
        self.log.add_step(agent, "hand-off", f"task {number}: {len(evidence)} findings")
        return {"evidence": evidence, "unfinished": unfinished}

    def gather_evidence(self, request: ResearchRequest, evidence: list[Evidence]) -> None:
        """Add what the agent finds to the evidence, and let it correct what fails a check."""
        task = request["task"]
        search_limit = SearchLimit(self.runner.settings.max_searches_per_task, self.log)
        text = f"{task.instruction}\n\nExpected output: {task.expected_output}"
        evidence += self.collect_evidence(request, text, search_limit, first_number=1)
        count = len(evidence)

        # Check the findings now, while the agent that found them can still correct them.
        rejected = self.reject_evidence(task.agent, evidence)
        if not rejected:
            return
        errors = "\n".join(f"{error}\n{to_json([item])}" for item, error in rejected)
        text += (
            f"\n\nFindings that are already accepted:\n{to_json(evidence)}"
            f"\n\nFindings that failed their check:\n{errors}"
            "\n\nReturn only corrections for the findings that failed, with any figures they "
            "need. If you cannot correct one, leave it out."
        )
        evidence += self.collect_evidence(request, text, search_limit, first_number=count + 1)
        self.reject_evidence(task.agent, evidence)

    def collect_evidence(
        self, request: ResearchRequest, text: str, search_limit: SearchLimit, first_number: int
    ) -> list[Evidence]:
        """Ask the agent for findings, and give each one an id."""
        agent = request["task"].agent
        findings = self.runner.run(agent, text, Findings, search_limit).findings
        evidence = [
            Evidence(id=f"T{request['task_number']}-{number}", **finding.model_dump())
            for number, finding in enumerate(findings, start=first_number)
        ]
        for item in evidence:
            if item.kind == "figure":
                # The table knows the page, so there is no need to trust the model with it.
                item.page = find_figure_page(item, self.runner.settings.database_url)
        return evidence

    def reject_evidence(self, agent: str, evidence: list[Evidence]) -> list[tuple[Evidence, str]]:
        """Take the evidence that fails its check out of the list, and return it with the reason.

        The writer never sees rejected evidence, so it cannot use it.
        """
        errors = find_rejected_evidence(evidence, self.runner.settings.database_url)
        rejected = [(item, errors[item.id]) for item in evidence if item.id in errors]
        for item, error in rejected:
            evidence.remove(item)
            self.log.add_step(agent, "rejected", f"{item.id}: {error}")
        return rejected

    def write(self, state: TeamState) -> TeamState:
        tasks = "\n".join(
            f"Task {number}: {instruction}"
            for number, instruction in state["approved_tasks"].items()
        )
        request = (
            f"{state['question']}\n\nTasks:\n{tasks}\n\nEvidence:\n{to_json(state['evidence'])}"
        )
        if state.get("problems"):
            request += f"\n\nYour earlier draft:\n{state['draft'].model_dump_json()}"
            request += f"\n\nProblems to fix:\n{describe_problems(state)}"

        draft = self.runner.run("writer", request, Draft)
        self.log.add_step("writer", "hand-off", f"{len(draft.statements)} statements drafted")
        return {"draft": draft}

    def verify(self, state: TeamState) -> TeamState:
        draft, evidence = state["draft"], state["evidence"]
        database_url = self.runner.settings.database_url

        # Code checks come first. If they fail, there is no need to pay for a model.
        problems = check_draft(draft, evidence, database_url)
        if draft.statements:
            left_out = find_left_out_tasks(
                draft, evidence, state["approved_tasks"], state["unfinished"]
            )
            problems += [left_out] if left_out else []
        if draft.statements and not problems:
            cited_ids = {id for statement in draft.statements for id in statement.evidence_ids}
            surrounding_texts = "\n\n".join(
                f"{item.id}: {read_surrounding_text(item, database_url)}"
                for item in evidence
                if item.kind == "quote" and item.id in cited_ids
            )
            request = (
                f"{state['question']}\n\nStatements:\n{draft.model_dump_json()}"
                f"\n\nEvidence:\n{to_json(evidence)}"
                f"\n\nReport text around each quote:\n{surrounding_texts}"
            )
            review = self.runner.run("verifier", request, Review)
            problems = review.problems
            draft = self.remove_answered_parts(state, review.wrongly_missing)
        elif evidence and not draft.statements and not state.get("failed_checks"):
            # Ask once more before giving up. A second empty draft is accepted as "not found".
            problems = [EMPTY_DRAFT]

        for problem in problems:
            detail = f"statement {problem.statement_number}, {problem.kind}: {problem.reason}"
            self.log.add_step("verifier", "problem", detail)
        self.log.add_step("verifier", "hand-off", f"{len(problems)} problems found")
        failed_checks = state.get("failed_checks", 0) + (1 if problems else 0)
        return {"draft": draft, "problems": problems, "failed_checks": failed_checks}

    def remove_answered_parts(self, state: TeamState, answered: list[AnsweredPart]) -> Draft:
        """An answer must not give a reason and then say that the reason was not found.

        Nothing is removed on the verifier's word alone. The statement must use evidence that was
        found for that part.
        """
        draft, removed = state["draft"], []
        for item in answered:
            if not 1 <= item.missing_number <= len(draft.missing):
                continue
            if not 1 <= item.statement_number <= len(draft.statements):
                continue
            part = draft.missing[item.missing_number - 1]
            is_answered = part.task_number is not None and is_task_answered(
                part.task_number,
                draft.statements[item.statement_number - 1].evidence_ids,
                state["evidence"],
                last_approved_task=max(state["approved_tasks"]),
            )
            if is_answered and part not in removed:
                removed.append(part)
                detail = f'"{part.part}" is answered by statement {item.statement_number}'
                self.log.add_step("verifier", "not missing", detail)
        still_missing = [part for part in draft.missing if part not in removed]
        return draft.model_copy(update={"missing": still_missing})

    def finish(self, state: TeamState) -> TeamState:
        if state["decision"] == "reject":
            answer = "Stopped: the plan was rejected."
            self.log.finish("rejected", answer)
            return {"answer": answer}

        unfinished = self.find_unfinished_tasks(state)
        answer = write_answer(state["draft"], state["evidence"], state["problems"], unfinished)
        if answer == NOT_FOUND:
            status = "not found"
        elif unfinished:
            status = "partly finished"
        else:
            status = "finished with unverified claims" if state["problems"] else "verified"
        self.log.finish(status, answer)
        return {"answer": answer}

    def find_unfinished_tasks(self, state: TeamState) -> dict[int, str]:
        """Return the tasks that reached a limit and that the answer does not cover."""
        cited_ids = [id for statement in state["draft"].statements for id in statement.evidence_ids]
        tasks = state["approved_tasks"]
        return {
            number: tasks[number]
            for number in state["unfinished"]
            if number in tasks
            and not is_task_answered(number, cited_ids, state["evidence"], max(tasks))
        }

    # The choices between steps

    def after_plan(self, state: TeamState) -> str | list[Send]:
        # A person approves the first plan. Fixing problems needs no second approval.
        if state.get("problems"):
            return start_research(state)
        return "approve"

    def after_approval(self, state: TeamState) -> str | list[Send]:
        if state["decision"] == "approve":
            return start_research(state)
        return "plan" if state["decision"] == "change" else "finish"

    def after_verify(self, state: TeamState) -> str:
        if not state["problems"] or state["failed_checks"] > MAXIMUM_REWORK_ROUNDS:
            return "finish"
        if any(problem.kind == "evidence" for problem in state["problems"]):
            return "plan"
        return "write"


def start_research(state: TeamState) -> list[Send]:
    """Start one "research" step for each task. LangGraph runs them at the same time."""
    first_number = state["tasks_planned"] - len(state["tasks"]) + 1
    return [
        Send("research", ResearchRequest(task_number=number, task=task))
        for number, task in enumerate(state["tasks"], start=first_number)
    ]


def describe_problems(state: TeamState) -> str:
    return "\n".join(
        f"- Statement {problem.statement_number}: {problem.reason}" for problem in state["problems"]
    )


def to_json(items: list) -> str:
    return json.dumps([item.model_dump(exclude_none=True) for item in items], ensure_ascii=False)
