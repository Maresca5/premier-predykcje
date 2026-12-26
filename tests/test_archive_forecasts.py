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


def write_bundle(path, now=None):
    now = pd.Timestamp.now(tz='UTC') if now is None else now
    year = now.year if now.month >= 7 else now.year - 1
    history_counts = {}
    for season in range(year, year - 4, -1):
        csv = sample_games().copy()
        csv['Date'] = pd.date_range(f'{season}-08-01', periods=len(csv)).strftime('%d/%m/%Y')
        csv['HST'], csv['AST'] = 5, 3
        csv.to_csv(path / f'{season}.csv', index=False)
        if season < year:
            history_counts[str(season)] = len(csv)
        else:
            current = csv
    def tagged(match):
        return {**match, 'competition': {'code': 'PL'}, 'season': {'startDate': f'{year}-08-01'}}
    finished = []
    for i, row in enumerate(current.itertuples()):
        match = fixture('FINISHED', (pd.to_datetime(row.Date, dayfirst=True, utc=True) + pd.Timedelta(hours=15)).isoformat())
        if row.HomeTeam == 'Beta':
            match['homeTeam'], match['awayTeam'] = match['awayTeam'], match['homeTeam']
        match.update(id=1000+i, score={'fullTime': {'home': row.FTHG, 'away': row.FTAG}})
        finished.append(tagged(match))
    match = tagged(fixture(kickoff=(now + pd.Timedelta(hours=24)).isoformat()))
    doc = dict(source='football-data.org', league='E0', season=year, fetched_at=now.isoformat(), matches=[*finished, match])
    checked = dict(league='E0', season=year, checked_at=now.isoformat(),
                   reference='Independent synthetic schedule', complete_window=True,
                   window_end=(now + pd.Timedelta(hours=96)).isoformat(), historical_counts=history_counts,
                   finished=[{'id': m['id'], 'kickoff': m['utcDate']} for m in finished],
                   upcoming=[{'id': match['id'], 'kickoff': match['utcDate']}])
    (path / 'fixtures.json').write_text(json.dumps(doc))
    (path / 'coverage.json').write_text(json.dumps(checked))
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


def test_stale_results_or_missing_detail_block_before_write(tmp_path):
    from archive_forecasts import capture
    now = pd.Timestamp('2026-12-26 10:00', tz='UTC')
    year, _ = write_bundle(tmp_path, now)
    csv_path = tmp_path / f'{year}.csv'
    data = pd.read_csv(csv_path)
    writes = []
    backend = lambda *a: writes.append(a)
    for bad in (data.iloc[:-1], data.assign(HST=float('nan')), data.assign(HC=-1), data.assign(FTHG=1.5)):
        bad.to_csv(csv_path, index=False)
        with pytest.raises(ValueError):
            capture(tmp_path, 'E0', year, backend, now=now.tz_localize(None))
        assert not writes


def test_missing_or_moved_fixture_blocks_and_verified_empty_is_explicit(tmp_path):
    from archive_forecasts import capture
    now = pd.Timestamp('2026-12-26 10:00', tz='UTC')
    year, doc = write_bundle(tmp_path, now)
    path, manifest_path = tmp_path / 'fixtures.json', tmp_path / 'coverage.json'
    schedule = doc['matches']
    doc['matches'] = schedule[:-1]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='oknie 72'):
        capture(tmp_path, 'E0', year, now=now.tz_localize(None))
    doc['matches'] = schedule
    original = schedule[-1]['utcDate']
    schedule[-1]['utcDate'] = (now + pd.Timedelta(hours=25)).isoformat()
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='oknie 72'):
        capture(tmp_path, 'E0', year, now=now.tz_localize(None))
    schedule[-1]['utcDate'] = original
    doc['matches'] = schedule[:-1]
    path.write_text(json.dumps(doc))
    manifest = json.loads(manifest_path.read_text())
    manifest['upcoming'] = []
    manifest_path.write_text(json.dumps(manifest))
    assert capture(tmp_path, 'E0', year, now=now.tz_localize(None))['status'] == 'verified_empty'
    manifest['complete_window'] = False
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='72 godzin'):
        capture(tmp_path, 'E0', year, now=now.tz_localize(None))


def test_invalid_immutable_forecast_not_counted(tmp_path):
    from archive_forecasts import capture, valid_payload
    now = pd.Timestamp('2026-12-26 10:00', tz='UTC')
    year, _ = write_bundle(tmp_path, now)
    for invalid in [None, [1, 0, 1], ['0.2', .3, .5], [.2, .3, .4]]:
        bad = dict(Gole=[1, 2], **{'1X2': invalid, 'Rzuty rożne': [4, 5], 'Żółte kartki': [1, 2]})
        assert not valid_payload(bad)
        report = capture(tmp_path, 'E0', year, lambda *args: ('saved', 'version', bad), now=now.tz_localize(None))
        assert report['confirmed'] == 0 and report['status'] == 'incomplete_archive'


def test_private_bundle_rejects_unexpected_and_duplicate_names(tmp_path):
    import io
    from zipfile import ZipFile
    from archive_bundle_download import unpack
    from archive_forecasts import CODES
    year = 2026
    files = [f'{code}/{name}' for code in CODES for name in (
        'fixtures.json', 'coverage.json', *(f'{y}.csv' for y in range(year, year-4, -1)))]
    for suffix in ('../outside.txt', files[0]):
        raw = io.BytesIO()
        with ZipFile(raw, 'w') as archive:
            for name in [*files, suffix]:
                archive.writestr(name, 'fixture-only test')
        with pytest.raises(ValueError):
            unpack(raw.getvalue(), tmp_path, year)
        assert not list(tmp_path.iterdir())
    raw = io.BytesIO()
    with ZipFile(raw, 'w') as archive:
        for name in files:
            archive.writestr(name, 'fixture-only test')
    unpack(raw.getvalue(), tmp_path, year)
    assert len(list(tmp_path.glob('*/*'))) == len(files)


def test_multileague_cli_reports_unavailable_leagues_without_fake_success(tmp_path):
    league_dir = tmp_path / 'E0'
    league_dir.mkdir()
    year, _ = write_bundle(league_dir)
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, 'archive_forecasts.py', '--all', '--season', str(year), '--input', str(tmp_path)],
                          cwd=root, capture_output=True, text=True, timeout=30)
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    assert proc.returncode == 2
    assert len(rows) == 8
    assert next(row for row in rows if row['league'] == 'E0')['complete_markets'] == 1
    assert sum(row['status'] == 'blocked' for row in rows) == 7
