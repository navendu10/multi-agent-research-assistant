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

INSERT INTO companies (id, name, currency, year_end_month) VALUES
    ('siemens', 'Siemens', 'EUR', 9),
    ('rockwell', 'Rockwell Automation', 'USD', 9),
    ('abb', 'ABB', 'USD', 12),
    ('schneider', 'Schneider Electric', 'EUR', 12),
    ('emerson', 'Emerson', 'USD', 9)
ON CONFLICT (id) DO NOTHING;
