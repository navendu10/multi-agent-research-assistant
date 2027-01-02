-- Safe to run more than once.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS companies (
    id              text PRIMARY KEY,
    name            text NOT NULL,
    currency        char(3) NOT NULL,
    year_end_month  smallint NOT NULL CHECK (year_end_month BETWEEN 1 AND 12)
);

CREATE TABLE IF NOT EXISTS reports (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    company_id   text NOT NULL REFERENCES companies (id),
    fiscal_year  smallint NOT NULL,
    title        text NOT NULL,
    source_url   text NOT NULL,
    sha256       char(64) NOT NULL UNIQUE,
    UNIQUE (company_id, fiscal_year)
);

-- Report text, cut into short passages. Each one keeps the page it came from.
CREATE TABLE IF NOT EXISTS passages (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    report_id    bigint NOT NULL REFERENCES reports (id) ON DELETE CASCADE,
    page         smallint NOT NULL,
    text         text NOT NULL,
    search_words tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX IF NOT EXISTS passages_search_words ON passages USING gin (search_words);

-- The meaning of each passage, as numbers. 384 is the length that the model in embeddings.py
-- gives. A search reads only one report, at most about 2,100 passages, so it needs no index.
ALTER TABLE passages ADD COLUMN IF NOT EXISTS embedding vector(384);

-- Key figures. The same year can appear twice for a company, because a later report can
-- restate an earlier year. The report_id says which report a value came from.
CREATE TABLE IF NOT EXISTS figures (
    report_id       bigint NOT NULL REFERENCES reports (id) ON DELETE CASCADE,
    fiscal_year     smallint NOT NULL,
    metric          text NOT NULL,
    label           text NOT NULL,
    value_millions  numeric NOT NULL,
    page            smallint NOT NULL,
    PRIMARY KEY (report_id, fiscal_year, metric)
);

INSERT INTO companies (id, name, currency, year_end_month) VALUES
    ('siemens', 'Siemens', 'EUR', 9),
    ('rockwell', 'Rockwell Automation', 'USD', 9),
    ('abb', 'ABB', 'USD', 12),
    ('schneider', 'Schneider Electric', 'EUR', 12),
    ('emerson', 'Emerson', 'USD', 9)
ON CONFLICT (id) DO NOTHING;

-- One row for each question asked, with the versions needed to explain its answer later.
CREATE TABLE IF NOT EXISTS runs (
    id                    text PRIMARY KEY,
    question              text NOT NULL,
    version               text NOT NULL CHECK (version IN ('single_agent', 'team')),
    model                 text NOT NULL,
    instructions_version  text NOT NULL,
    skills                text NOT NULL,
    status                text NOT NULL DEFAULT 'started',
    answer                text,
    started_at            timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE runs ADD COLUMN IF NOT EXISTS search text NOT NULL DEFAULT 'keyword';

-- Everything that happened in a run, in order. This is what "research-team trace" shows.
CREATE TABLE IF NOT EXISTS run_steps (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id         text NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    agent          text NOT NULL,
    kind           text NOT NULL,
    detail         text NOT NULL,
    input_tokens   integer NOT NULL DEFAULT 0,
    output_tokens  integer NOT NULL DEFAULT 0,
    seconds        real NOT NULL DEFAULT 0,
    happened_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS run_steps_run_id ON run_steps (run_id);

-- Who approved, changed or rejected each plan.
CREATE TABLE IF NOT EXISTS approvals (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id       text NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    decision     text NOT NULL CHECK (decision IN ('approve', 'change', 'reject')),
    comment      text NOT NULL,
    decided_by   text NOT NULL,
    decided_at   timestamptz NOT NULL DEFAULT now()
);
