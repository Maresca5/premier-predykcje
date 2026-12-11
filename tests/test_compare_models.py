import unittest

import numpy as np
import pandas as pd

from compare_models import compare, legacy_corners
from test_app import sample_games


class ComparisonTests(unittest.TestCase):
    def test_legacy_uses_two_totals_last_ten_and_each_samples_clock(self):
        dates = pd.date_range('2025-01-01', periods=11, freq='30D')
        home = pd.DataFrame(dict(Date=dates, HomeTeam='H', AwayTeam='X',
                                 HC=[900]+list(range(10)), AC=2))
        away = pd.DataFrame(dict(Date=dates+pd.Timedelta(days=12), HomeTeam='Y',
                                 AwayTeam='A', HC=4, AC=3))
        weights = np.maximum(.01, np.exp(-np.arange(9,-1,-1)))
        expected = round((np.average(np.arange(10)+2, weights=weights)+7)/2, 2)
        self.assertEqual(legacy_corners(pd.concat([home, away]), 'H', 'A'), expected)

    def test_missing_corners_leave_goals_paired_and_future_does_not_leak(self):
        games = sample_games()
        day = games.Date.iloc[-2]
        games.loc[games.Date == day, 'HC'] = np.nan
        rows, n = compare(games, 'Premier League', day, day)
        self.assertEqual(n, 1)
        self.assertEqual(len(rows), 5)
        games.loc[games.Date > day, ['FTHG','FTAG','HC','AC']] = 100
        self.assertEqual(rows, compare(games, 'Premier League', day, day)[0])

    def test_current_corners_and_league_keep_side_errors(self):
        games = sample_games()
        day = games.Date.iloc[-1]
        rows, _ = compare(games, 'Premier League', day, day)
        corners = {r['variant']: r for r in rows if r['metric'] == 'corners'}
        self.assertEqual(len(corners), 6)
        self.assertEqual(corners['current_NB']['mae'], corners['current_P']['mae'])
        self.assertTrue(np.isfinite(corners['current_NB']['away_mae']))
        self.assertTrue(np.isnan(corners['legacy_P']['home_mae']))
