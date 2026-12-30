# Multi-agent research assistant

A team of AI agents that answers research questions about five industrial automation companies. The agents plan the work, search published annual reports, calculate in code, and check every claim against its source before answering.

**Status:** early build. Setup works; the agents come next.

| Module | What it adds | State |
| --- | --- | --- |
| 1. Setup | Settings, local database, model adapter, secret scan, automatic tests | Built |
| 2. Foundation | Report loading, search, figures table, single-agent baseline | Next |
| 3. Agent team | Supervisor, researcher, analyst, writer, verifier, two skills | Planned |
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

## Use Amazon Bedrock

1. Sign in to AWS on your machine with `aws configure sso` or `aws configure`.
2. Copy `.env.example` to `.env`, then set `MODEL_MODE=bedrock`, `BEDROCK_MODEL_ID`, `AWS_REGION` and `AWS_PROFILE`.
3. Run `uv run research-team setup` again. It sends one short message to the model, which AWS charges for.

Never put AWS keys in this repository or in `.env`.

## Find your way around the code

Start with `cli.py`. It runs the setup command and calls the other files in order.

| File in `src/research_team/` | What it does |
| --- | --- |
| `cli.py` | Runs `research-team setup` and prints the result of each check |
| `config.py` | Reads the settings, such as which model to use |
| `db.py` | Creates the database tables and reads from them |
| `schema.sql` | Defines the tables and lists the five companies |
| `models.py` | Chooses the language model: Amazon Bedrock or sample responses |

The sample responses are in `recordings/sample.json`. The tests in `tests/` show how each part should behave.

## Develop

```sh
uv run pre-commit install   # scan for secrets and check style on every commit
uv run pytest               # needs the database running
```

GitHub runs the same checks on every pull request, and scans the full history for secrets.
