"""Chronological evaluation of sports forecasts against a weighted league baseline."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from app import (COUNT_THRESHOLDS, FORECAST_METRICS, LIGI, clean_results, count_distribution,
                 forecast_count_model, goal_outcomes, match_forecasts, score_matrix, season_code,
                 typical_count_range)


def evaluate(league, code, tau, directory, seasons):
    history = pd.concat([
        clean_results(pd.read_csv(directory / f'{season_code(year)}-{code}.csv', encoding_errors='replace'), year)
        .assign(season=year) for year in seasons
    ], ignore_index=True).sort_values('Date')
    rows = []
    for season in seasons[1:]:
        for match in history[history.season == season].itertuples(index=False):
            past = history[(history.Date < match.Date) & (history.season >= season - 1)]
            estimates = match_forecasts(past, match.HomeTeam, match.AwayTeam, match.Date, tau)
            row = match._asdict()
            outcome = np.eye(3)[int(np.sign(match.FTAG - match.FTHG)) + 1]
            for metric, fields, _ in FORECAST_METRICS:
                actual = row[fields[0]] + row[fields[1]]
                estimate = estimates[metric]
                entry = dict(league=league, season=season, metric=metric, date=match.Date,
                             home=match.HomeTeam, away=match.AwayTeam,
                             available=int(pd.notna(actual)), forecast=int(estimate is not None))
                if estimate is None or pd.isna(actual):
                    rows.append(entry)
                    continue
                home, away, _, _, base_home, base_away = estimate[:6]
                total, baseline = home + away, base_home + base_away
                entry.update(mae=abs(total - actual), baseline_mae=abs(baseline - actual))
                if metric == 'Gole':
                    probability, base_probability = (np.array(goal_outcomes(score_matrix(h, a)))
                                                      for h, a in [(home, away), (base_home, base_away)])
                    entry.update(loss=-np.log(probability @ outcome), baseline_loss=-np.log(base_probability @ outcome),
                                 brier=np.square(probability - outcome).sum(),
                                 baseline_brier=np.square(base_probability - outcome).sum())
                    for name, chance, hit in zip(('home_win', 'draw', 'away_win'), probability, outcome):
                        entry[f'{name}_predicted'] = chance
                        entry[f'{name}_observed'] = hit
                else:
                    counts = past[list(fields)].sum(axis=1, min_count=2).dropna()
                    mean, variance = counts.mean(), counts.var()
                    model = forecast_count_model(metric, estimate)
                    lower, upper, probability = typical_count_range(model)
                    for threshold in COUNT_THRESHOLDS[metric]:
                        entry[f'at_least_{threshold}_predicted'] = model.sf(threshold - 1)
                        entry[f'at_least_{threshold}_observed'] = int(actual >= threshold)
                    entry.update(range_probability=probability, range_covered=int(lower <= actual <= upper),
                                 range_width=upper - lower + 1,
                                 loss=-poisson.logpmf(actual, total), baseline_loss=-poisson.logpmf(actual, baseline),
                                 candidate_loss=-count_distribution(total, estimate[6]).logpmf(actual),
                                 observed=actual, predicted=total, dispersion=variance / mean if mean else np.nan)
                rows.append(entry)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Directory with Football-Data CSVs, e.g. 2526-E0.csv')
    parser.add_argument('seasons', type=int, nargs='+', help='First season for warm-up, later seasons for evaluation')
    parser.add_argument('--league', choices=list(LIGI), action='append', help='Repeat to select leagues (default: original five leagues)')
    parser.add_argument('--output', type=Path, help='Optional per-match CSV output')
    args = parser.parse_args()
    if len(args.seasons) < 2 or sorted(set(args.seasons)) != args.seasons:
        parser.error('Provide at least two distinct season start years in chronological order.')
    rows = []
    for league in args.league or ('Premier League', 'La Liga', 'Bundesliga', 'Serie A', 'Ligue 1'):
        code, _, tau = LIGI[league]
        rows.extend(evaluate(league, code, tau, args.directory, args.seasons))
    results = pd.DataFrame(rows)
    print(results.groupby(['season', 'metric']).mean(numeric_only=True).round(3).to_string())
    intervals = results.dropna(subset=['range_probability']).copy()
    intervals['probability_bin'] = pd.cut(intervals.range_probability, bins=np.arange(0, 1.01, 0.05),
                                          include_lowest=True)
    summary = intervals.groupby(['season', 'metric', 'probability_bin'], observed=True).agg(
        n=('range_covered', 'size'), forecast=('range_probability', 'mean'),
        observed=('range_covered', 'mean'))
    print('\nTypical range coverage by probability bin')
    print(summary.round(3).to_string())
    for predicted in (col for col in results if col.endswith('_predicted')):
        event = predicted.removesuffix('_predicted')
        observed = f'{event}_observed'
        scored = results.dropna(subset=[predicted]).copy()
        scored['bin'] = pd.cut(scored[predicted], bins=np.linspace(0, 1, 11), include_lowest=True)
        print(event)
        print(scored.groupby(['season', 'metric', 'bin'], observed=True).agg(
            n=(observed, 'size'), predicted=(predicted, 'mean'), observed=(observed, 'mean')
        ).round(3).to_string())
    if args.output:
        results.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
