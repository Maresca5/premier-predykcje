"""First pre-match observation on an explicitly provisioned persistent SQLite volume."""
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

MODEL_VERSION = "zipybets-b6a1fbf"


def observation(path, fixture, kickoff, payload=None):
    if payload is None and not Path(path).is_file():
        return None
    with closing(sqlite3.connect(path, timeout=2)) as db, db:
        if payload is None and not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='match_forecast_v1'").fetchone():
            return None
        if payload is not None:
            db.execute("""CREATE TABLE IF NOT EXISTS match_forecast_v1 (
            fixture TEXT PRIMARY KEY, kickoff TEXT NOT NULL, saved TEXT NOT NULL,
            version TEXT NOT NULL, payload TEXT NOT NULL, CHECK(saved < kickoff))""")
            db.execute("""INSERT INTO match_forecast_v1
                SELECT ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ','now'), ?, ?
                WHERE julianday('now') < julianday(?)
                ON CONFLICT(fixture) DO NOTHING""",
                (fixture, kickoff, MODEL_VERSION, json.dumps(payload, allow_nan=False), kickoff))
        record = db.execute("""SELECT saved, version, payload FROM match_forecast_v1
                               WHERE fixture=? AND julianday(kickoff)=julianday(?) AND julianday(saved)<julianday(?)""", (fixture, kickoff, kickoff)).fetchone()
    if record:
        return record[0], record[1], json.loads(record[2])


class ForecastDatabaseError(OSError):
    """Contains only a fixed user-facing diagnostic."""


def database_url(value):
    from psycopg import ProgrammingError
    from psycopg.conninfo import conninfo_to_dict

    value = value.strip()
    snippet = re.fullmatch(r"""psql +(['"])(postgres(?:ql)?://[^'"]+)\1""", value)
    if snippet:
        value = snippet[2]
    if re.fullmatch(r"""postgres(?:ql)?://[^\s'"\x00-\x1f]+""", value):
        try:
            if conninfo_to_dict(value).get('host'):
                return value
        except (ProgrammingError, ValueError):
            pass
    raise ForecastDatabaseError('Magazyn prognoz: niepoprawny format adresu PostgreSQL.')


def postgres_observation(dsn, fixture, kickoff, payload=None):
    """Use the database clock and preserve the first committed observation."""
    import psycopg
    from psycopg.types.json import Jsonb

    url = database_url(dsn)
    try:
        connection = psycopg.connect(url, connect_timeout=8, prepare_threshold=None)
    except (psycopg.Error, ValueError):
        raise ForecastDatabaseError('Magazyn prognoz: błąd połączenia z PostgreSQL.') from None

    try:
        with connection as db:
            db.execute("SET LOCAL statement_timeout = '3s'")
            db.execute("SET LOCAL lock_timeout = '1500ms'")
            db.execute("SET LOCAL TIME ZONE 'UTC'")
            if not db.execute("SELECT to_regclass('public.match_forecast_v1')").fetchone()[0]:
                if payload is None:
                    return None
                # Serialize first-time schema creation across Streamlit sessions.
                db.execute("SELECT pg_advisory_xact_lock(171490351)")
                db.execute("""CREATE TABLE IF NOT EXISTS public.match_forecast_v1 (
                    fixture text PRIMARY KEY, kickoff timestamptz NOT NULL, saved timestamptz NOT NULL,
                    version text NOT NULL, payload jsonb NOT NULL, CHECK(saved < kickoff))""")
            if payload is not None:
                db.execute("""WITH stamp AS MATERIALIZED (SELECT clock_timestamp() AS ts)
                    INSERT INTO public.match_forecast_v1 (fixture,kickoff,saved,version,payload)
                    SELECT %s,%s,ts,%s,%s FROM stamp WHERE ts < %s::timestamptz
                    ON CONFLICT(fixture) DO NOTHING""",
                    (fixture, kickoff, MODEL_VERSION, Jsonb(payload), kickoff))
            record = db.execute("""SELECT saved, version, payload FROM public.match_forecast_v1
                WHERE fixture=%s AND kickoff=%s::timestamptz AND saved < %s::timestamptz""", (fixture, kickoff, kickoff)).fetchone()
        if record:
            return record[0].isoformat(), record[1], record[2]
    except (psycopg.Error, ValueError):
        raise ForecastDatabaseError('Magazyn prognoz: błąd operacji PostgreSQL.') from None
