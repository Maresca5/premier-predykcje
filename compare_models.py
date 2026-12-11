"""Paired daily walk-forward evaluation on locally supplied season CSVs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from app import (LIGI, clean_results, count_distribution, forecast_counts, forecast_goals,
                 goal_outcomes, score_matrix, season_code, weighted_mean)


def legacy_corners(past, home, away):
    sides = []
    for column, club in [('HomeTeam', home), ('AwayTeam', away)]:
        games = past[past[column] == club].sort_values('Date').tail(10)
        games = games[(games.HC >= 0) & (games.AC >= 0)]
        if games.empty:
            return None
        sides.append(weighted_mean(games.assign(total=games.HC + games.AC), 'total', 30))
    return round(sum(sides) / 2, 2)


def compare(history, league, start, end):
    tau = LIGI[league][2]
    rows = []
    eligible = history[history.Date.between(start, end)]
    for game in eligible.itertuples(index=False):
        season = game.Date.year - int(game.Date.month < 7)
        past = history[history.Date.between(pd.Timestamp(season - 3, 7, 1), game.Date, inclusive='left')]
        args = past, game.HomeTeam, game.AwayTeam, game.Date
        meta = dict(league=league, date=game.Date, home=game.HomeTeam, away=game.AwayTeam)
        goals = forecast_goals(*args, tau)
        if goals:
            outcome = 1 + int(np.sign(game.FTAG - game.FTHG))
            for variant, rates in [('league', goals[4:6]), ('current', goals[:2]),
                                   ('tau90', forecast_goals(*args, 90)[:2]),
                                   ('shrink35', forecast_goals(*args, tau, small_sample_shrink=.35)[:2]),
                                   ('no_form', forecast_goals(*args, tau, use_form=False)[:2])]:
                prob = np.array(goal_outcomes(score_matrix(*rates)))
                fav = prob.argmax()
                rows.append(dict(**meta, metric='goals', variant=variant,
                                 mae=abs(sum(rates)-game.FTHG-game.FTAG),
                                 brier=sum((prob-np.eye(3)[outcome])**2), loss=-np.log(prob[outcome]),
                                 predicted=prob[fav], observed=int(fav == outcome)))
        corners = forecast_counts(*args, tau, ('HC', 'AC'))
        old = legacy_corners(past, game.HomeTeam, game.AwayTeam)
        if corners and old is not None and game.HC >= 0 and game.AC >= 0:
            actual = game.HC + game.AC
            for name, mean in [('league', sum(corners[4:6])), ('current', sum(corners[:2])), ('legacy', old)]:
                for distribution, size in [('P', None), ('NB', corners[6])]:
                    model = count_distribution(mean, size)
                    prob = model.sf(9)
                    hit = int(actual >= 10)
                    side = corners[:2] if name == 'current' else corners[4:6] if name == 'league' else None
                    rows.append(dict(**meta, home_mae=abs(side[0]-game.HC) if side else np.nan,
                                     away_mae=abs(side[1]-game.AC) if side else np.nan, metric='corners', variant=f'{name}_{distribution}',
                                     mae=abs(mean-actual), brier=(prob-hit)**2,
                                     loss=-model.logsf(9) if hit else -model.logcdf(9),
                                     predicted=prob, observed=hit))
    return rows, len(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--start', required=True, type=pd.Timestamp)
    parser.add_argument('--end', required=True, type=pd.Timestamp)
    parser.add_argument('--league', action='append', required=True, choices=LIGI)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.end < args.start:
        parser.error('end must follow start')
    rows = []
    for league in dict.fromkeys(args.league):
        code = LIGI[league][0]
        parts = []
        first = args.start.year - int(args.start.month < 7)
        last = args.end.year - int(args.end.month < 7)
        for year in range(first-3, last+1):
            file = args.directory / f'{season_code(year)}-{code}.csv'
            if file.exists():
                parts.append(clean_results(pd.read_csv(file, encoding_errors='replace'), year))
            elif year >= first:
                parser.error(f'missing evaluation season: {file.name}')
            else:
                print(f'{league}: missing history {year}')
        history = pd.concat(parts, ignore_index=True).sort_values('Date')
        result, n = compare(history, league, args.start, args.end)
        print(f'{league}: fixtures={n}, paired historical shots='
              f'{history.dropna(subset=["HST","AST"]).shape[0]}/{len(history)}')
        rows.extend(result)
    if not rows:
        print('No paired forecasts.')
        return
    frame = pd.DataFrame(rows)
    if args.output:
        frame.to_csv(args.output, index=False)
    for keys in [['metric','variant'], ['league','metric','variant']]:
        print(frame.groupby(keys).agg(n=('mae','size'), MAE=('mae','mean'), Brier=('brier','mean'),
              logloss=('loss','mean'), predicted=('predicted','mean'), observed=('observed','mean')).round(4).to_string())

    frame['bin'] = pd.cut(frame.predicted, np.linspace(0, 1, 11), include_lowest=True)
    print(frame.groupby(['metric','variant','bin'], observed=True).agg(
        n=('observed','size'), predicted=('predicted','mean'), observed=('observed','mean')).round(4).to_string())
    if 'home_mae' in frame:
        print(frame[frame.variant.isin(['current_P','league_P'])].groupby(['league','variant'])[
            ['home_mae','away_mae']].mean().round(4))


if __name__ == '__main__':
    main()
