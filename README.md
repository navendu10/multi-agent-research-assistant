# Multi-agent research assistant

[![CI](https://github.com/navendu10/multi-agent-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/navendu10/multi-agent-research-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

A team of AI agents that answers research questions about industrial automation companies, using only their published annual reports. Every figure names the page it came from, and the design checks every claim before an answer goes out.

> **Status: in development.** The single-agent baseline works on a sample question. The agent team is next. Nothing has been tested with a real language model yet.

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
| Runs one sample question without an AWS account | Ready |
| Scans every commit for secrets | Ready |
| Plans the work and waits for your approval | Planned |
| Researches in parallel, then verifies every claim against its source | Planned |
| Uses written skills that can be switched on and off | Planned |
| Shows a trace of every step, with its cost and time | Planned |

## Architecture

The design has five agents that share one record of evidence. The verifier decides whether an answer can go out.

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

What runs today is the single agent that this team will be measured against:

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
| Models | [Amazon Bedrock](https://aws.amazon.com/bedrock/), or stored sample responses |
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
OK      Model: sample responses in use; Amazon Bedrock was not called
```

If port 5433 is already in use, copy `.env.example` to `.env` and set `DB_PORT`.

**2. Load the reports**

```sh
uv run research-team load
```

This downloads eight annual reports, about 85 MB, from the companies' own websites. If a site refuses the download, the message tells you which PDF to save by hand and where.

**3. Ask a question**

```sh
uv run research-team ask "How fast did automation revenue grow at Siemens and ABB in their latest fiscal year?"
```

Without Amazon Bedrock, only this question has an answer. The tools really run, but the reply was written by hand to show how the agent works.

### Use Amazon Bedrock

1. Sign in to AWS on your machine with `aws configure sso` or `aws configure`.
2. Copy `.env.example` to `.env`, then set `MODEL_MODE=bedrock`, `BEDROCK_MODEL_ID`, `AWS_REGION` and `AWS_PROFILE`.
3. Run `uv run research-team setup` again. It sends one short message to the model, which AWS charges for.

Never put AWS keys in this repository or in `.env`.

## Project structure

Start with `cli.py`. Each command there calls one of the other files.

```
src/research_team/
  cli.py            The setup, load and ask commands
  config.py         Settings, such as which model to use
  single_agent.py   The single agent and its instructions
  tools.py          The agent's three tools: search, figures and calculator
  loading.py        Downloads and checks the reports, then saves text and figures
  models.py         Chooses the language model
  db.py             Creates the database tables
  schema.sql        Defines the tables and lists the five companies
sources/            The list of reports, and the key figures with their pages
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
- [ ] **Rockwell Automation:** add its two reports
- [ ] **Agent team:** five agents, two skills, plan approval, verification
- [ ] **Test questions:** 50 questions with agreed answers, 10 for tuning and 40 for the final test
- [ ] **Demo:** web page, run trace, measured results

## Limitations

- Four of the five companies are loaded: Siemens, ABB, Schneider Electric and Emerson.
- Search matches words. Search by meaning needs Amazon Bedrock and comes later.
- Page numbers count from the first page of the PDF, so they can differ from the number printed on the page.
- Answers are for research and are not investment advice.

## License

The code is available under the [MIT License](LICENSE). The annual reports belong to the companies that published them and are not included in this repository.
