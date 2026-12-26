"""Capture pre-match forecasts from independently checked, private data bundles.

No network fetches in this module. Preview by default; --write uses the store.
"""
import argparse
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from app import (LIGI, LEAGUE_ICONS, archive_backend, archive_candidates, archive_pending,
                 archive_payload, clean_results, match_forecasts, merge_fixtures)
from forecast_store import ForecastDatabaseError

CODES = {code: tau for code, _, tau in LIGI.values()}
REQUIRED_COLUMNS = {'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HC', 'AC', 'HY', 'AY', 'HST', 'AST'}
COUNTS = sorted(REQUIRED_COLUMNS - {'Date', 'HomeTeam', 'AwayTeam'})
MARKETS = ('Gole', 'Rzuty rożne', 'Żółte kartki')


class BundleValidationError(ValueError):
    """Controlled, non-sensitive message for an input validation error."""


def utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is None:
        raise BundleValidationError('Brak dokładnego czasu UTC.')
    return stamp.tz_convert(None)


def fresh(value, now):
    stamp = utc(value)
    if not pd.Timedelta(0) <= now - stamp <= pd.Timedelta(hours=24):
        raise BundleValidationError('Potwierdzenie danych jest starsze niż 24 godziny lub z przyszłości.')
    return stamp


def fixture_key(item, date_field):
    ident = item.get('id')
    if type(ident) is not int or ident <= 0:
        raise BundleValidationError('Nieprawidłowy identyfikator meczu.')
    return ident, utc(item[date_field])


def unique_keys(items, date_field):
    keys = [fixture_key(x, date_field) for x in items]
    if len({ident for ident, _ in keys}) != len(keys):
        raise BundleValidationError('Powtórzony identyfikator meczu.')
    return set(keys)


def checked_table(folder, season, expected_count=None):
    raw = pd.read_csv(folder / f'{season}.csv', encoding='utf-8-sig')
    if not REQUIRED_COLUMNS.issubset(raw.columns):
        raise BundleValidationError(f'Niepełny schemat CSV sezonu {season}.')
    table = clean_results(raw, season)
    if table.empty or len(table) != len(raw):
        raise BundleValidationError(f'Puste, zdublowane lub nieprawidłowe wiersze CSV sezonu {season}.')
    counts = table[COUNTS].to_numpy(dtype=float)
    if not (np.isfinite(counts).all() and (counts >= 0).all() and (counts == np.floor(counts)).all()):
        raise BundleValidationError(f'Brak lub błędna statystyka goli, rożnych, kartek lub strzałów celnych w sezonie {season}.')
    if expected_count is not None and (type(expected_count) is not int or expected_count <= 0 or len(table) != expected_count):
        raise BundleValidationError(f'Niepełne pokrycie sezonu {season}.')
    return table


def load_bundle(folder, code, year, now):
    doc = json.loads((folder / 'fixtures.json').read_text(encoding='utf-8'))
    manifest = json.loads((folder / 'coverage.json').read_text(encoding='utf-8'))
    for item in (doc, manifest):
        if item['league'] != code or item['season'] != year:
            raise BundleValidationError('Niezgodna liga lub sezon pakietu.')
    if doc['source'] != 'football-data.org':
        raise BundleValidationError('Niezgodne źródło identyfikatorów terminarza.')
    fresh(doc['fetched_at'], now)
    fresh(manifest['checked_at'], now)
    end = utc(manifest['window_end'])
    if end < now + pd.Timedelta(hours=72) or manifest.get('complete_window') is not True:
        raise BundleValidationError('Niezależna kontrola nie obejmuje najbliższych 72 godzin.')
    if not isinstance(manifest.get('reference'), str) or not manifest['reference'].strip():
        raise BundleValidationError('Brak opisu niezależnego źródła kontroli.')
    matches = doc['matches']
    if not isinstance(matches, list) or not matches:
        raise BundleValidationError('Brak terminarza.')
    unique_keys(matches, 'utcDate')
    seen_finished, seen_window = [], []
    for item in matches:
        ident, kickoff = fixture_key(item, 'utcDate')
        if (item.get('competition', {}).get('code') != LEAGUE_ICONS[code]
                or not str(item.get('season', {}).get('startDate', '')).startswith(f'{year}-')
                or not pd.Timestamp(year, 7, 1) <= kickoff < pd.Timestamp(year + 1, 7, 1)):
            raise BundleValidationError('Błędna liga, sezon lub data spotkania w terminarzu.')
        status = item.get('status')
        if status == 'FINISHED' and kickoff < now:
            seen_finished.append(item)
        elif status == 'FINISHED' or (status not in ('FINISHED', 'POSTPONED', 'CANCELLED', 'AWARDED') and kickoff < now - pd.Timedelta(hours=4)):
            raise BundleValidationError('Niespójny lub nieaktualny status wcześniejszego meczu.')
        if now < kickoff <= now + pd.Timedelta(hours=72):
            if status == 'TIMED':
                seen_window.append(item)
            elif status not in ('POSTPONED', 'CANCELLED'):
                raise BundleValidationError('Brak potwierdzonej godziny/statusu w oknie zapisu.')
    # The independent manifest covers all past completed fixtures and the entire future window.
    expected_finished = unique_keys(manifest['finished'], 'kickoff')
    expected_window = {key for key in unique_keys(manifest['upcoming'], 'kickoff') if now < key[1] <= now + pd.Timedelta(hours=72)}
    if expected_finished != unique_keys(seen_finished, 'utcDate'):
        raise BundleValidationError('Niezgodna lista zakończonych meczów w terminarzu.')
    if expected_window != unique_keys(seen_window, 'utcDate'):
        raise BundleValidationError('Niezgodna lista spotkań w oknie 72 godzin.')
    tables = [checked_table(folder, year)]
    for season in range(year - 1, year - 4, -1):
        tables.append(checked_table(folder, season, manifest['historical_counts'][str(season)]))
    base = tables[0]
    current, schedule, _, _ = merge_fixtures(base, matches)
    # Compare against ORIGINAL CSV, before merge_fixtures can synthesize score-only rows.
    past = schedule[schedule.Status.eq('FINISHED')]
    expected_rows = set()
    for row in past.itertuples():
        if row.Unmapped or not isinstance(row.Wynik, str) or ':' not in row.Wynik:
            raise BundleValidationError('Niepotwierdzone mapowanie lub wynik zakończonego spotkania.')
        hg, ag = map(int, row.Wynik.split(':'))
        signature = (row.Data.normalize(), row.Gospodarz, row.Gość, hg, ag)
        if signature in expected_rows:
            raise BundleValidationError('Niejednoznaczne dopasowanie zakończonych spotkań.')
        expected_rows.add(signature)
    csv_rows = {(r.Date.normalize(), r.HomeTeam, r.AwayTeam, int(r.FTHG), int(r.FTAG)) for r in base.itertuples()}
    if expected_rows != csv_rows:
        raise BundleValidationError('Wyniki/statystyki bieżącego sezonu nie pokrywają zakończonych spotkań.')
    if len(current) != len(base):
        raise BundleValidationError('Łączenie danych zmieniło zweryfikowany zestaw wyników.')
    return current, schedule, pd.concat([current, *tables[1:]], ignore_index=True)


def valid_vector(value, length, probability=False):
    return (isinstance(value, (tuple, list)) and len(value) == length
            and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in value)
            and (not probability or (all(v <= 1 for v in value) and abs(sum(value) - 1) < 1e-6)))


def valid_payload(payload):
    return (isinstance(payload, dict) and valid_vector(payload.get('1X2'), 3, True)
            and all(valid_vector(payload.get(label), 2) for label in MARKETS))


def capture(folder, code, year, backend=None, *, now=None):
    if now is None:
        now = pd.Timestamp.now(tz='UTC').tz_localize(None)
    current, schedule, history = load_bundle(folder, code, year, now)
    fixtures = archive_candidates(schedule, now)
    report = dict(league=code, mode='write' if backend else 'preview',
                  eligible=len(fixtures), with_1x2=0, without_1x2=0,
                  complete_markets=0, confirmed=0, status='verified_empty' if fixtures.empty else 'checked')
    prepared = []
    for row in fixtures.sort_values('Data').itertuples():
        forecasts = match_forecasts(history, row.Gospodarz, row.Gość, row.Data, CODES[code]) if not row.Unmapped else {}
        payload = archive_payload(row, forecasts, current, now) if forecasts else None
        if not payload or not valid_vector(payload.get('1X2'), 3, True):
            report['without_1x2'] += 1
            continue
        report['with_1x2'] += 1
        if valid_payload(payload):
            report['complete_markets'] += 1
            prepared.append((row, forecasts))
    # Preflight the entire league before doing any writes. Incomplete payloads must not become immutable records.
    if len(prepared) != len(fixtures):
        report['status'] = 'incomplete_forecasts'
        return report
    if backend:
        for row, forecasts in prepared:
            record = archive_pending(row, forecasts, current, code, now, backend)
            if record and isinstance(record[1], str) and record[1] and valid_payload(record[2]):
                try:
                    saved = utc(record[0])
                    if saved < row.Data and saved <= pd.Timestamp.now(tz='UTC').tz_localize(None):
                        report['confirmed'] += 1
                except (ValueError, TypeError):
                    pass
        if report['confirmed'] != report['eligible']:
            report['status'] = 'incomplete_archive'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--league', choices=CODES)
    group.add_argument('--all', action='store_true', help='Każda liga w osobnym podkatalogu kodu ligi.')
    parser.add_argument('--season', type=int, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    backend = archive_backend() if args.write else None
    if args.write and backend is None:
        parser.exit(2, 'Brak konfiguracji magazynu prognoz.\n')
    failed = incomplete = False
    for code in (CODES if args.all else (args.league,)):
        try:
            report = capture(args.input / code if args.all else args.input, code, args.season, backend)
        except ForecastDatabaseError as exc:
            report = dict(league=code, status='blocked', error=str(exc))
            failed = True
        except BundleValidationError as exc:
            report = dict(league=code, status='blocked', error=str(exc))
            failed = True
        except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error) as exc:
            # Never include paths, raw data, or connection information in job logs.
            report = dict(league=code, status='blocked', error_type=type(exc).__name__)
            failed = True
        else:
            incomplete |= report['status'] in ('incomplete_forecasts', 'incomplete_archive')
        print(json.dumps(report, ensure_ascii=False))
    return 2 if failed else 1 if incomplete else 0


if __name__ == '__main__':
    raise SystemExit(main())
