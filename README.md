# Multi-agent research assistant

A team of AI agents that answers research questions about five industrial automation companies. The agents plan the work, search published annual reports, calculate in code, and check every claim against its source before answering.

**Status:** early build. The single agent works on a sample question. It has not yet been tested with a real model.

| Module | What it adds | State |
| --- | --- | --- |
| 1. Setup | Settings, local database, model adapter, secret scan, automatic tests | Built |
| 2. Foundation | Report loading, search, figures table, single-agent baseline | Built, except the two Rockwell reports |
| 3. Agent team | Supervisor, researcher, analyst, writer, verifier, two skills | Next |
| 4. Test questions | 50 questions with agreed answers | Planned |
| 5. Demo | Web page, run trace, measured results | Planned |

Companies: Siemens, Rockwell Automation, ABB, Schneider Electric and Emerson. Only their published reports are used.

## Get started

You need [Docker](https://docs.docker.com/get-started/get-docker/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). You don't need an AWS account yet.

```sh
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

## Load the reports and ask a question

```sh
uv run research-team load
uv run research-team ask "How fast did automation revenue grow at Siemens and ABB in their latest fiscal year?"
```

`load` downloads eight annual reports, about 85 MB, from the companies' own websites. If a site refuses the download, the message tells you which PDF to save by hand and where.

Without Amazon Bedrock, only the question above has an answer. The tools really run, but the reply was written by hand to show how the agent works.

## Use Amazon Bedrock

1. Sign in to AWS on your machine with `aws configure sso` or `aws configure`.
2. Copy `.env.example` to `.env`, then set `MODEL_MODE=bedrock`, `BEDROCK_MODEL_ID`, `AWS_REGION` and `AWS_PROFILE`.
3. Run `uv run research-team setup` again. It sends one short message to the model, which AWS charges for.

Never put AWS keys in this repository or in `.env`.

## Find your way around the code

Start with `cli.py`. Each command there calls one of the other files.

| File in `src/research_team/` | What it does |
| --- | --- |
| `cli.py` | Runs the `setup`, `load` and `ask` commands |
| `config.py` | Reads the settings, such as which model to use |
| `db.py` | Creates the database tables |
| `schema.sql` | Defines the tables and lists the five companies |
| `loading.py` | Downloads the reports, checks them and saves their text and figures |
| `tools.py` | The agent's three tools: search, figures and calculator |
| `single_agent.py` | The single agent and its instructions |
| `models.py` | Chooses the language model: Amazon Bedrock or sample responses |

| Folder | What it holds |
| --- | --- |
| `sources/` | The list of reports, and the key figures with the page each one came from |
| `recordings/` | The sample responses |
| `tests/` | Examples of how each part should behave |

Page numbers count from the first page of the PDF, so they can differ from the number printed on the page. Search currently matches words. Search by meaning needs Amazon Bedrock and comes later.

## Develop

```sh
uv run pre-commit install   # scan for secrets and check style on every commit
uv run pytest               # needs the database running
```

GitHub runs the same checks on every pull request, and scans the full history for secrets.
