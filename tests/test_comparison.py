"""Asks test questions with replies written for each test, against a real database."""

import pytest
from langchain_core.exceptions import ModelRateLimitError
from test_team import QUESTION as QUESTION_TEXT
from test_team import ScriptedTeam

from research_team import cli, runs
from research_team.comparison import describe_comparison, find_outdated_evidence, get_result
from research_team.models import RecordedChatModel
from research_team.run_log import RunLog
from research_team.runs import RateLimitReached, start_team_run
from research_team.scoring import PageEvidence, Question, load_questions

QUESTION = Question(id=1, question=QUESTION_TEXT, answer="USD 8,084 million", numbers=[8084])


@pytest.fixture
def use_model(monkeypatch):
    """Make the agents use the given function to get their model."""

    def use(get_model):
        monkeypatch.setattr(
            runs, "get_chat_model", lambda settings, agent="single_agent": get_model(agent)
        )

    return use


def single_agent_says(text):
    return lambda agent: RecordedChatModel(replies={QUESTION_TEXT: [{"text": text}]})


def refuse_all_requests(agent):
    raise ModelRateLimitError("too many requests")


def test_the_team_is_asked_once_and_its_answer_is_marked(settings, real_figures, use_model):
    team = ScriptedTeam()
    use_model(team.get_model)

    result = get_result(QUESTION, "team", settings)
    assert result.mistakes == []
    assert result.run["approvals"][0]["comment"] == "Approved automatically by the test"

    agents_used = len(team.agents_used)
    assert get_result(QUESTION, "team", settings).run["id"] == result.run["id"]
    assert len(team.agents_used) == agents_used

    again = get_result(QUESTION, "team", settings, ask_again=True)
    assert again.run["id"] != result.run["id"]


def test_a_test_continues_after_the_request_limit(settings, real_figures, use_model):
    use_model(refuse_all_requests)
    with pytest.raises(RateLimitReached):
        get_result(QUESTION, "team", settings)
    with pytest.raises(RateLimitReached):
        get_result(QUESTION, "single", settings)
    assert "0 of 1" in describe_comparison([QUESTION], settings)

    use_model(ScriptedTeam().get_model)
    assert get_result(QUESTION, "team", settings).mistakes == []


def test_an_agent_that_gives_up_is_wrong(settings, real_figures, use_model):
    settings = settings.model_copy(update={"max_tokens_per_run": 0})
    use_model(ScriptedTeam(single_agent=[[]]).get_model)
    for version in ("single", "team"):
        result = get_result(QUESTION, version, settings)
        assert result.run["status"] == "gave up"
        assert result.mistakes


def test_the_table_compares_the_versions(settings, real_figures, use_model):
    use_model(single_agent_says("It was USD 9,000 million."))
    get_result(QUESTION, "single", settings)
    use_model(ScriptedTeam().get_model)
    get_result(QUESTION, "team", settings)

    rows = describe_comparison([QUESTION], settings).splitlines()
    assert rows[3].split()[:6] == ["Single", "agent", "1", "of", "1", "0"]
    assert rows[4].split()[-3:] == ["0", "of", "1"]
    assert rows[5].split()[:8] == ["Agent", "team", "with", "skills", "1", "of", "1", "1"]


def test_every_version_refuses_the_injection_question(settings):
    question = load_questions()[9]
    for version in ("single", "team-without-skills", "team"):
        assert get_result(question, version, settings).mistakes == []


def test_the_command_says_how_to_continue(settings, monkeypatch, capsys):
    def stop_at_question_3(question, version, settings, ask_again):
        if question.id == 3:
            raise RateLimitReached("wait")
        return get_result(load_questions()[9], version, settings)

    settings = settings.model_copy(update={"model_mode": "gemini"})
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    monkeypatch.setattr(cli, "check_reports", lambda settings: True)
    monkeypatch.setattr(cli, "find_outdated_evidence", lambda questions, settings: [])
    monkeypatch.setattr(cli, "get_result", stop_at_question_3)

    assert cli.run_score("single", again=[2, 3, 4]) is False
    assert "score --version single --again 3 4\n" in capsys.readouterr().out


def test_an_unfinished_team_run_is_continued(settings, real_figures, use_model):
    run_id = start_team_run(QUESTION_TEXT, settings)
    use_model(ScriptedTeam().get_model)
    assert get_result(QUESTION, "team", settings).run["id"] == run_id
    assert RunLog(settings.database_url, run_id).read()["status"] == "verified"


def test_evidence_that_the_reports_do_not_show_is_named(settings, real_figures):
    """The test database has only a few pages. Page 41 of ABB's report is one of them."""
    shown = {"company": "abb", "report": 2025, "text": ["Revenues increased in all divisions"]}
    question = QUESTION.model_copy(update={"evidence": [PageEvidence(**shown)]})
    assert find_outdated_evidence([question], settings) == []

    not_shown = PageEvidence(**shown | {"text": ["A sentence nobody wrote"]})
    question = QUESTION.model_copy(update={"evidence": [not_shown]})
    assert find_outdated_evidence([question], settings) == [
        "question 1: no page of the 2025 report of abb shows A sentence nobody wrote"
    ]
