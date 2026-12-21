import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from forecast_store import observation
from test_app import fixture, sample_games


def render_archive_sample():
    now = pd.Timestamp.now(tz='UTC')
    games = sample_games()
    upcoming = []
    for ident, round_no, status, hours in [
        (100, 8, 'TIMED', 6), (101, 9, 'TIMED', 29),
        (102, 9, 'POSTPONED', 32), (103, 9, 'TIMED', 100),
        (104, 9, 'SCHEDULED', 38), (105, 9, 'TIMED', -1),
    ]:
        upcoming.append({**fixture(status, (now + pd.Timedelta(hours=hours)).isoformat()),
                         'matchday': round_no, 'id': ident})
    with patch.object(app, 'load_results', return_value=(games, '')), \
            patch.object(app, 'load_fixtures', return_value=(upcoming, '')), \
            patch.object(app, 'league_market', return_value=None):
        app.main()


def test_archives_other_round_without_opening_it(tmp_path, monkeypatch):
    path = tmp_path / 'only-test.sqlite'
    monkeypatch.setenv('ZIPYBETS_FORECAST_DB', str(path))
    monkeypatch.delenv('ZIPYBETS_FORECAST_DATABASE_URL', raising=False)
    test = AppTest.from_string('from test_archive_forecasts import render_archive_sample\nrender_archive_sample()').run(timeout=30)
    assert not test.exception
    assert next(item for item in test.selectbox if item.label == 'Kolejka').value == 8

    def rows():
        with sqlite3.connect(path) as db:
            return db.execute('SELECT fixture,kickoff,saved,payload FROM match_forecast_v1 ORDER BY fixture').fetchall()

    snapshot = rows()
    assert [r[0] for r in snapshot] == ['football-data.org/E0/100', 'football-data.org/E0/101']
    now = pd.Timestamp.now(tz='UTC').tz_localize(None)
    for _, kickoff, saved, raw in snapshot:
        assert saved < kickoff
        expected = app.match_forecasts(pd.concat([sample_games()] * 4, ignore_index=True), 'Alpha', 'Beta', pd.Timestamp(kickoff).tz_localize(None), 30)
        payload = json.loads(raw)
        assert payload['1X2'] == pytest.approx(app.goal_outcomes(app.score_matrix(*expected['Gole'][:2])))
        assert 0 < (pd.Timestamp(kickoff).tz_localize(None) - now).total_seconds() < 72 * 3600
    test.run(timeout=30)
    assert not test.exception
    assert rows() == snapshot


def test_read_does_not_create_store_or_reassign_to_new_kickoff(tmp_path):
    path = tmp_path / 'read-test.sqlite'
    assert observation(path, 'E0/42', '2099-01-01T00:00:00Z') is None
    assert not path.exists()
    stored = observation(path, 'E0/42', '2099-01-01T00:00:00Z', {'Gole': [1, 2]})
    assert stored is not None
    assert observation(path, 'E0/42', '2099-01-02T00:00:00Z') is None
    assert observation(path, 'E0/42', '2099-01-01T00:00:00Z') == stored


def write_bundle(path):
    now = pd.Timestamp.now(tz='UTC')
    year = now.year if now.month >= 7 else now.year - 1
    for season in range(year, year - 4, -1):
        csv = sample_games().copy()
        csv['Date'] = pd.date_range(f'{season}-08-01', periods=len(csv)).strftime('%d/%m/%Y')
        csv.to_csv(path / f'{season}.csv', index=False)
    match = fixture(kickoff=(now + pd.Timedelta(hours=24)).isoformat())
    match['competition'] = {'code': 'PL'}
    match['season'] = {'startDate': f'{year}-08-01'}
    doc = dict(source='football-data.org', league='E0', season=year, fetched_at=now.isoformat(), matches=[match])
    (path / 'fixtures.json').write_text(json.dumps(doc))
    return year, doc


def test_headless_preview_write_and_rejection(tmp_path):
    year, doc = write_bundle(tmp_path)
    path = tmp_path / 'cli.sqlite'
    env = dict(os.environ, ZIPYBETS_FORECAST_DB=str(path))
    env.pop('ZIPYBETS_FORECAST_DATABASE_URL', None)
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, 'archive_forecasts.py', '--league', 'E0', '--season', str(year), '--input', str(tmp_path)]

    def run(*extra):
        return subprocess.run([*cmd, *extra], cwd=root, env=env, capture_output=True, text=True, timeout=30)

    preview = run()
    assert preview.returncode == 0, preview.stderr
    assert json.loads(preview.stdout)['with_1x2'] == 1
    assert not path.exists()
    written = run('--write')
    assert written.returncode == 0, written.stderr
    assert json.loads(written.stdout)['confirmed'] == 1
    doc['fetched_at'] = (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=2)).isoformat()
    (tmp_path / 'fixtures.json').write_text(json.dumps(doc))
    assert run('--write').returncode == 2
    with sqlite3.connect(path) as db:
        assert db.execute('SELECT count(*) FROM match_forecast_v1').fetchone()[0] == 1
