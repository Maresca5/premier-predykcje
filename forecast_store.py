"""First pre-match observation on an explicitly provisioned persistent SQLite volume."""
from contextlib import closing
import json
import sqlite3

MODEL_VERSION = "zipybets-b6a1fbf"


def observation(path, fixture, kickoff, payload=None):
    with closing(sqlite3.connect(path, timeout=2)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS match_forecast_v1 (
            fixture TEXT PRIMARY KEY, kickoff TEXT NOT NULL, saved TEXT NOT NULL,
            version TEXT NOT NULL, payload TEXT NOT NULL, CHECK(saved < kickoff))""")
        if payload is not None:
            db.execute("""INSERT INTO match_forecast_v1
                SELECT ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ','now'), ?, ?
                WHERE julianday('now') < julianday(?)
                ON CONFLICT(fixture) DO NOTHING""",
                (fixture, kickoff, MODEL_VERSION, json.dumps(payload, allow_nan=False), kickoff))
        record = db.execute("""SELECT saved, version, payload FROM match_forecast_v1
                               WHERE fixture=? AND saved < ?""", (fixture, kickoff)).fetchone()
    if record:
        return record[0], record[1], json.loads(record[2])


def postgres_observation(dsn, fixture, kickoff, payload=None):
    """Use the database clock and preserve the first committed observation."""
    import psycopg
    from psycopg.types.json import Jsonb

    try:
        with psycopg.connect(dsn, connect_timeout=3,
                             options='-c statement_timeout=3000 -c lock_timeout=1500 -c timezone=UTC') as db:
            if not db.execute("SELECT to_regclass('public.match_forecast_v1')").fetchone()[0]:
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
                WHERE fixture=%s AND saved < %s::timestamptz""", (fixture, kickoff)).fetchone()
        if record:
            return record[0].isoformat(), record[1], record[2]
    except (psycopg.Error, ValueError):
        raise OSError('Magazyn prognoz jest niedostępny.') from None
