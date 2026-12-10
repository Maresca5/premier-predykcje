"""First pre-match observation on an explicitly provisioned persistent SQLite volume."""
from contextlib import closing
import json
import sqlite3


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
                (fixture, kickoff, 'zipybets-b6a1fbf', json.dumps(payload, allow_nan=False), kickoff))
        record = db.execute("""SELECT saved, version, payload FROM match_forecast_v1
                               WHERE fixture=? AND saved < ?""", (fixture, kickoff)).fetchone()
    if record:
        return record[0], record[1], json.loads(record[2])
