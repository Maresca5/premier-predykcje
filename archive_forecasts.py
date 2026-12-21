"""Capture upcoming fixtures from a fresh, authorized local input bundle.

No network data fetches. Preview by default; --write uses the configured store.
"""
import argparse
import json
from pathlib import Path
import sqlite3

import pandas as pd

from app import (LIGI, LEAGUE_ICONS, archive_backend, archive_candidates, archive_pending,
                 archive_payload, clean_results, match_forecasts, merge_fixtures)
from forecast_store import ForecastDatabaseError

CODES = {code: tau for code, _, tau in LIGI.values()}
REQUIRED_COLUMNS = {'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HC', 'AC', 'HY', 'AY', 'HST', 'AST'}


def load_bundle(folder, code, year, now):
    doc = json.loads((folder / 'fixtures.json').read_text(encoding='utf-8'))
    if doc['source'] != 'football-data.org' or doc['league'] != code or doc['season'] != year:
        raise ValueError('Niezgodne źródło, liga lub sezon terminarza.')
    stamp = pd.Timestamp(doc['fetched_at'])
    if stamp.tz is None or pd.isna(stamp):
        raise ValueError('Znacznik czasu terminarza musi zawierać strefę.')
    age = now - stamp.tz_convert(None)
    if not pd.Timedelta(0) <= age <= pd.Timedelta(hours=24):
        raise ValueError('Terminarz ma ponad 24 godziny albo pochodzi z przyszłości.')
    matches = doc['matches']
    if not isinstance(matches, list) or not matches:
        raise ValueError('Brak terminarza.')
    ids = set()
    for item in matches:
        if (type(item.get('id')) is not int or item['id'] <= 0 or item['id'] in ids
                or item.get('competition', {}).get('code') != LEAGUE_ICONS[code]
                or not str(item.get('season', {}).get('startDate', '')).startswith(f'{year}-')):
            raise ValueError('Błędny identyfikator, liga lub sezon meczu w terminarzu.')
        ids.add(item['id'])
    tables = []
    for season in range(year, year - 4, -1):
        raw = pd.read_csv(folder / f'{season}.csv', encoding='utf-8-sig')
        if not REQUIRED_COLUMNS.issubset(raw.columns):
            raise ValueError(f'Niepełny schemat CSV sezonu {season}.')
        table = clean_results(raw, season)
        if table.empty:
            raise ValueError(f'Brak wyników w CSV sezonu {season}.')
        tables.append(table)
    current, schedule, _, _ = merge_fixtures(tables[0], matches)
    return current, schedule, pd.concat([current, *tables[1:]], ignore_index=True)


def capture(folder, code, year, backend=None, *, now=None):
    if now is None:
        now = pd.Timestamp.now(tz='UTC').tz_localize(None)
    current, schedule, history = load_bundle(folder, code, year, now)
    fixtures = archive_candidates(schedule, now)
    report = dict(league=code, mode='write' if backend else 'preview',
                  eligible=len(fixtures), with_1x2=0, without_1x2=0, confirmed=0)
    for row in fixtures.sort_values('Data').itertuples():
        if row.Unmapped:
            report['without_1x2'] += 1
            continue
        forecasts = match_forecasts(history, row.Gospodarz, row.Gość, row.Data, CODES[code])
        payload = archive_payload(row, forecasts, current, now)
        if not payload or payload['1X2'] is None:
            report['without_1x2'] += 1
            continue
        report['with_1x2'] += 1
        if backend:
            record = archive_pending(row, forecasts, current, code, now, backend)
            if record and record[2].get('1X2') is not None:
                report['confirmed'] += 1
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--league', required=True, choices=CODES)
    parser.add_argument('--season', type=int, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    backend = archive_backend() if args.write else None
    if args.write and backend is None:
        parser.exit(2, 'Brak konfiguracji magazynu prognoz.\n')
    try:
        report = capture(args.input, args.league, args.season, backend)
    except ForecastDatabaseError as exc:
        parser.exit(2, f'{exc}\n')
    except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error):
        parser.exit(2, 'Nie można przetworzyć pakietu danych lub zapisać prognoz. Sprawdź wejścia i magazyn.\n')
    print(json.dumps(report, ensure_ascii=False))
    return 1 if args.write and report['confirmed'] != report['eligible'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
