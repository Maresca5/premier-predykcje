"""Build the non-commercial historical PL demo offline from pinned 11footy and local season CSVs."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from app import clean_results, forecast_goals, goal_outcomes, score_matrix

RELEASE = '11footy-2026-11-10'
SHA256 = '1611ac251fbb98f1abe4ea1a4e7b5f8dcd77906f7a6c1b57f62108d7b1c08d7f'
ALIASES = {'AFC Bournemouth':'Bournemouth', 'Brighton & Hove Albion':'Brighton',
           'Leeds United':'Leeds', 'Manchester City':'Man City', 'Manchester United':'Man United',
           'Newcastle United':'Newcastle', 'Nottingham Forest':"Nott\'m Forest",
           'Tottenham Hotspur':'Tottenham', 'West Ham United':'West Ham',
           'Wolverhampton Wanderers':'Wolves', 'Ipswich Town':'Ipswich', 'Leicester City':'Leicester'}


def totals(shots, stats):
    tracked = shots[shots.layer == 'tracked']
    if tracked.shot_id.isna().any() or tracked.shot_id.duplicated().any():
        raise ValueError('Invalid tracked shot identifiers')
    keys = ['match_id', 'team_id']
    groups = tracked.groupby(keys).xg
    counts = groups.agg(['size', 'count', 'sum', 'min', 'max'])
    expected = stats[stats.layer == 'feed'].set_index(keys).shots
    joined = counts.join(expected, validate='one_to_one')
    valid = (joined['size'] == joined['count']) & (joined['count'] == joined.shots)
    return joined.loc[valid & (joined['min'] >= 0) & (joined['max'] <= 1), 'sum']


def build(archive, csv_dir):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Unexpected release archive')
    with ZipFile(archive) as zipped:
        def read(name):
            return pd.read_csv(zipped.open(name+'.csv'), low_memory=False)
        sides = totals(read('shots'), read('match_team_statistics'))
        teams = read('teams').set_index('team_id').name.replace(ALIASES)
        matches = read('matches').query("competition_code == 'PL' and status == 'played'").copy()
    for side in ['home','away']:
        ids = matches[side+'_team_id']
        matches[side] = ids.map(teams)
        matches[side+'_xg'] = sides.reindex(pd.MultiIndex.from_arrays([matches.match_id,ids])).to_numpy()
    complete = matches.dropna(subset=['home_xg','away_xg'])
    games = pd.concat([clean_results(pd.read_csv(csv_dir/file), year)
                       for year,file in [(2024,'2425-E0.csv'),(2025,'2526-E0.csv')]], ignore_index=True)
    lookup = complete.rename(columns={'home':'HomeTeam','away':'AwayTeam'}).assign(Date=pd.to_datetime(complete.local_date))
    keys = ['Date','HomeTeam','AwayTeam']
    history = games.merge(lookup.loc[~lookup.duplicated(keys, keep=False), keys+['away_xg','home_xg']],
                          on=keys, how='left', validate='one_to_one').sort_values(keys)
    evaluation = history[history.Date >= '2025-07-01']
    records = []
    for match in evaluation.itertuples():
        past = history[(history.Date < match.Date) & (history.Date >= match.Date-pd.Timedelta(days=120))]
        home = past[past.HomeTeam == match.HomeTeam].tail(5)
        away = past[past.AwayTeam == match.AwayTeam].tail(5)
        if min(len(home),len(away)) < 3 or home.home_xg.isna().any() or away.home_xg.isna().any():
            continue
        rates = forecast_goals(history,match.HomeTeam,match.AwayTeam,match.Date,30)
        if rates is None:
            continue
        base = np.array(rates[:2])
        signal = np.array([(home.home_xg.mean()+away.home_xg.mean())/2,
                           (away.away_xg.mean()+home.away_xg.mean())/2])
        pilot = .8*base + .2*signal
        result = 1 + int(np.sign(match.FTAG-match.FTHG))
        row = dict(date=str(match.Date.date()), home=match.HomeTeam, away=match.AwayTeam,
                   last_input=str(max(home.Date.max(),away.Date.max()).date()), base=base.tolist(), pilot=pilot.tolist())
        for name, pair in [('base',base),('pilot',pilot)]:
            probs = np.array(goal_outcomes(score_matrix(*pair)))
            row[name+'_loss'] = -np.log(probs[result])
            row[name+'_brier'] = sum((probs-np.eye(3)[result])**2)
            row[name+'_mae'] = abs(pair.sum()-match.FTHG-match.FTAG)
        records.append(row)
    if not records:
        raise ValueError('No paired observations')
    scores = pd.DataFrame(records)
    return dict(source='11footy', release=RELEASE, license='CC BY-NC 4.0', played=len(matches),
                covered=len(complete), latest=complete.local_date.max(), last_played=matches.local_date.max(),
                eligible=len(evaluation), n=len(scores), start=scores.date.min(), end=scores.date.max(),
                shot_pairs=int(history[['HST','AST']].notna().all(axis=1).sum()), history=len(history),
                metrics=scores.filter(regex='_(loss|brier|mae)$').mean().to_dict(),
                example={key:records[-1][key] for key in ['date','home','away','last_input','base','pilot']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('csv_dir',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(args.archive,args.csv_dir),indent=2)+'\n', encoding='utf-8')
