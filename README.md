# Multi-agent research assistant

[![CI](https://github.com/navendu10/multi-agent-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/navendu10/multi-agent-research-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

A team of AI agents that answers research questions about industrial automation companies, using only their published annual reports. Every figure names the page it came from, and the design checks every claim before an answer goes out.

> **Status: in development.** The single agent and the agent team each work on a sample question, with agent replies written by hand. Nothing has been tested with a real language model yet.

**Contents:** [Why](#why) · [Features](#features) · [Architecture](#architecture) · [Key results](#key-results) · [Getting started](#getting-started) · [Project structure](#project-structure) · [Roadmap](#roadmap) · [Limitations](#limitations) · [License](#license)

## Why

Comparing companies from their annual reports is easy to get wrong. For example, ABB's automation revenue for 2024 is $6,756 million in its 2024 report and $7,692 million in its 2025 report, because ABB moved its Machine Automation division into that business (2025 report, page 114). Siemens and Schneider Electric report in euros, the others in dollars. Financial years end in different months.

A single AI agent can miss details like these. This project tests whether a team of agents, with one dedicated to checking the others, does better, and what the extra accuracy costs.

## Features

| Feature | State |
| --- | --- |
| Loads annual reports and keeps the page number of every passage | Ready |
| Refuses a key figure that is not on the page it cites | Ready |
| Keeps restated figures side by side, each with its source report | Ready |
| Does all arithmetic in code, not in the model's text | Ready |
| Plans the work and waits for your approval or changes | Ready |
| Researches in parallel, then checks every claim against its source | Ready |
| Sends failed work back, at most twice, and marks what is still unverified | Ready |
| Uses written [skills](skills) that can be switched on and off | Ready |
| Resumes a stopped run without repeating finished steps | Ready |
| Shows a trace of every step, tool call and approval, with tokens, cost and time | Ready |
| Limits each agent to its own tools, and logs any other attempt | Ready |
| Screens questions and report text for common prompt injection phrases, and caps tokens per run | Ready |
| Runs two sample questions without an AWS account | Ready |
| Scans every commit for secrets | Ready |
| Offers report search and key figures through Model Context Protocol (MCP) servers | Ready |
| Searches by meaning as well as by keyword, using embeddings | Ready |
| Web page | Planned |

## Architecture

Five agents share one record of evidence. The verifier decides whether an answer can go out.

```mermaid
flowchart TD
    user([Question]) --> supervisor[Supervisor<br/>plans and assigns tasks]
    supervisor <--> approval{{You approve the plan}}
    supervisor --> researcher[Document researcher<br/>searches the reports]
    supervisor --> analyst[Data analyst<br/>looks up and calculates]
    researcher --> evidence[(Shared evidence<br/>claim, value, period, page)]
    analyst --> evidence
    evidence --> writer[Writer<br/>drafts from evidence only]
    evidence --> verifier[Verifier<br/>checks every claim]
    writer --> verifier
    verifier -- wording wrong --> writer
    verifier -- evidence missing --> supervisor
    verifier -- pass --> brief([Cited answer])
```

Each agent has one job and only the tools that job needs:

| Agent | Tools | Skill |
| --- | --- | --- |
| Supervisor | None | None |
| Document researcher | Search reports | [Read a financial report](skills/read-financial-report/SKILL.md) |
| Data analyst | Look up figures, calculate | None |
| Writer | None | None |
| Verifier | None | [Verify claims](skills/verify-claims/SKILL.md) |

The main design choices:

- **Code checks before the model does.** Code confirms that each quote is on its page, each figure is in the checked table, each calculation repeats, and each number in the answer has a source. It also rejects a reason for one result, such as orders, given as the reason for another, such as revenue. A draft that leaves out a part of the approved plan goes back to the writer. Evidence that fails its check goes back to the agent that found it, and never reaches the writer. The verifier's model then judges only the meaning.
- **A stuck agent cannot use up the whole run.** Each task has a limited number of searches, and research stops while there are still tokens left to write. The answer then lists what was not finished. `MAX_SEARCHES_PER_TASK` and `MAX_TOKENS_PER_RUN` set the limits.
- **Growth must come from one report.** This stops the restatement mistake described above.
- **Agents hand over fixed fields, not free text.** See [`formats.py`](src/research_team/team/formats.py).
- **Tools for data run as separate MCP servers.** One searches the reports and one looks up figures. They never receive the model key, and other agents could use them unchanged. The calculator needs no data, so it stays an ordinary function.
- **Search combines words and meaning.** Word search is good at exact names. Search by meaning finds the same idea in other words. Setting `SEARCH_MODE=keyword` switches the second one off, to measure the difference.
- **Code writes the citations.** The answer cannot cite a page that no agent found.
- **Every answer can be explained later.** The database keeps who approved the plan, and the versions of the model, instructions and skills. Each version includes a short code worked out from the text, so even an edit that nobody recorded is noticed.

The team will be measured against this single agent:

```mermaid
flowchart LR
    question([Question]) --> agent[Single agent]
    agent <--> search[Search reports]
    agent <--> figures[Look up figures]
    agent <--> calculator[Calculate]
    search --> database[(PostgreSQL)]
    figures --> database
    agent --> answer([Answer with pages])
```

| Part | Technology |
| --- | --- |
| Agents | Python, [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) and LangChain |
| Models | [Google Gemini](https://ai.google.dev/gemini-api/docs), [Amazon Bedrock](https://aws.amazon.com/bedrock/), or stored sample responses |
| Tools | Two [MCP](https://modelcontextprotocol.io/) servers, started by the app |
| Search by meaning | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), a small free model that runs on your machine through [FastEmbed](https://github.com/qdrant/fastembed) |
| Database | PostgreSQL with [pgvector](https://github.com/pgvector/pgvector), in Docker |
| Quality checks | pytest, Ruff, Gitleaks and GitHub Actions |

## Key results

**Pending.** No results have been measured yet. The final test will use 40 questions with answers agreed in advance, and compare three versions:

| Version | Correct answers | Cost per question | Time per question |
| --- | --- | --- | --- |
| Single agent | Pending | Pending | Pending |
| Agent team without skills | Pending | Pending | Pending |
| Agent team with skills | Pending | Pending | Pending |

The agent team's target is at least 36 correct answers out of 40.

Code marks the answers, so the same answer always gets the same mark. An answer is correct when it gives the agreed numbers, cites a page that shows the agreed evidence and mentions the required points. The evidence is a sentence or a figure, not a page number, so any page that shows it counts.

## Getting started

You need [Docker](https://docs.docker.com/get-started/get-docker/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). You don't need an AWS account to try the sample question.

**1. Install and check**

```sh
git clone https://github.com/navendu10/multi-agent-research-assistant.git
cd multi-agent-research-assistant
uv sync
docker compose up -d --wait
uv run research-team setup
```

You should see:

```
OK      Database: 5 companies loaded
OK      Search: by word and by meaning
OK      Model: sample responses in use; no real model was called
```

If port 5433 is already in use, copy `.env.example` to `.env` and set `DB_PORT`.

**2. Load the reports**

```sh
uv run research-team load
```

There are ten annual reports, about 90 MB. The command downloads eight of them from the companies' own websites. The two from Rockwell Automation are on a site that refuses automatic downloads, so save them by hand first:

| Open and save | As |
| --- | --- |
| [Rockwell Automation 2025](https://www.sec.gov/Archives/edgar/data/1024478/000130817925000664/rok015024-ars.pdf) | `data/reports/rockwell-2025.pdf` |
| [Rockwell Automation 2026](https://www.sec.gov/Archives/edgar/data/1024478/000102447826000095/rok016157-arsa.pdf) | `data/reports/rockwell-2026.pdf` |

Without them, the other eight still load, and both sample questions work.

After the reports, the command prepares the search by meaning. This takes a few minutes and runs on your machine, with no limits or cost. To skip it and search by word only, set `SEARCH_MODE=keyword` in `.env`.

**3. Ask the agent team**

```sh
uv run research-team ask --team "How fast did automation revenue grow at Siemens and ABB in their latest fiscal year, and what drove it?"
```

The team shows its plan. Press Enter to approve it, or type what to change. The answer starts like this:

```
Siemens grew faster: its automation revenue rose 10.6%, against 5.1% at ABB. [1][2]
```

It ends with a list of sources and the id of the run. Use that id to see every step, or to continue a run that stopped:

```sh
uv run research-team trace RUN_ID
uv run research-team resume RUN_ID
```

**4. Compare it with the single agent**

```sh
uv run research-team ask "How fast did automation revenue grow at Siemens and ABB in their latest fiscal year?"
```

Without a real model, only these two questions have an answer. The tools, checks and saving really run, but the agents' replies were written by hand, so a changed plan comes back the same.

With a real model, add `--no-skills` to run the team without its skills.

### Use a real model

Choose one provider. In both cases, copy `.env.example` to `.env` first.

**Google Gemini (recommended)**

1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. In `.env`, set `MODEL_MODE=gemini` and `GOOGLE_API_KEY`.
3. Run `uv run research-team setup` again. It sends one short message to the model.

The free tier allows few requests. The app spaces them out, at 10 a minute unless you change `GEMINI_REQUESTS_PER_MINUTE`. If the limit is still reached, the run is saved and can be resumed. Google may use what you send on the free tier to improve its products, so send only public information.

**Amazon Bedrock**

1. Sign in to AWS on your machine with `aws login`, or with `aws configure sso` if your organization uses single sign-on.
2. In `.env`, set `MODEL_MODE=bedrock`, `BEDROCK_MODEL_ID`, `AWS_REGION` and `AWS_PROFILE`.
3. Run `uv run research-team setup` again. It sends one short message to the model, which AWS charges for.

To see costs in the trace, set `INPUT_TOKEN_PRICE` and `OUTPUT_TOKEN_PRICE` to your model's prices.

Keep the Gemini key only in `.env`, which Git ignores. Never put AWS keys in this repository or in `.env`.

### Ask the test questions

With a real model, this asks the team the 10 tuning questions in [`questions/tuning.yaml`](questions/tuning.yaml), marks each answer and prints a table that compares the versions:

```sh
uv run research-team score
uv run research-team score --version single
uv run research-team score --version team-without-skills
```

Plans are approved automatically here, and the log says so. Saved answers are used again, so a test that reaches the free tier's limit continues where it stopped. After a change to the code, add `--again` to ask all the questions again, or `--again 3 7` for only some.

## Project structure

Start with `team/graph.py`. It shows the whole path a question takes, and each step calls one of the other files.

```
src/research_team/
  cli.py            The commands
  runs.py           Starts, continues and resumes runs
  team/
    graph.py        The path a question takes through the team
    agents.py       What each agent is told, and which tools it may use
    formats.py      The fixed formats agents use to hand over work
    checks.py       The checks done in code
    answer.py       Writes the final answer with its citations
  single_agent.py   The single agent and its instructions
  comparison.py     Asks the test questions and compares the versions
  scoring.py        Marks an answer to a test question
  servers/
    documents.py    The MCP server that searches the reports
    figures.py      The MCP server that looks up key figures
    connection.py   Starts the servers and hands their tools to the agents
  embeddings.py     Turns text into numbers that stand for its meaning
  tools.py          What the tools do: search, figures and calculator
  skills.py         Loads the skills
  fingerprint.py    Gives a text a short code, to notice any change
  screening.py      Looks for prompt injection
  run_log.py        Records steps, tokens, time and approvals
  trace.py          Shows the record of a run
  loading.py        Downloads and checks the reports, then saves text and figures
  models.py         Chooses the language model
  config.py         Settings, such as which model to use
  db.py             Creates the database tables
  schema.sql        Defines the tables and lists the five companies
skills/             The two written guides that agents can load
sources/            The list of reports, and the key figures with their pages
questions/          The test questions with their agreed answers
recordings/         The sample responses
tests/              Examples of how each part should behave
```

### Run the checks

```sh
uv run pre-commit install   # scan for secrets and check style on every commit
uv run pytest               # needs the database running
```

GitHub runs the same checks on every pull request, and scans the full history for secrets.

## Roadmap

- [x] **Setup:** settings, local database, model adapter, secret scan, automatic tests
- [x] **Foundation:** report loading, search, figures table, single-agent baseline
- [x] **Rockwell Automation:** add its two reports
- [x] **Agent team:** five agents, two skills, plan approval, verification, resume, trace
- [x] **MCP servers:** offer the search and figures tools through the Model Context Protocol
- [x] **Search by meaning:** embeddings stored in pgvector, combined with keyword search
- [ ] **Test questions:** 50 questions with agreed answers, 10 for tuning and 40 for the final test
- [ ] **Demo:** web page, measured results

## Limitations

- The text of Rockwell's 2025 report comes from a scan-like layer in the PDF, so some words are split and a dollar sign can appear as "S". Its key figures were checked against the page.
- Injection screening catches common phrases only. As a second safeguard, no agent has a tool that can change or send anything.
- The marks come from numbers, pages and words. Code cannot tell whether a sentence makes sense, so a person should still read the answers.
- Search still misses some passages. In 72 trial searches for five known sentences, it found the sentence 49 times, against 42 times by word only. The tuning questions will measure the effect on answers.
- Page numbers count from the first page of the PDF, so they can differ from the number printed on the page.
- Answers are for research and are not investment advice.

## License

The code is available under the [MIT License](LICENSE). The annual reports belong to the companies that published them and are not included in this repository.
