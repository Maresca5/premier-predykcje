import unittest

import numpy as np
import pandas as pd
from unittest.mock import patch

import benchmark


class BacktestTests(unittest.TestCase):
    def fixtures(self):
        dates = pd.date_range('2026-07-01', periods=25)
        past = pd.DataFrame(dict(Date=dates, HomeTeam='A', AwayTeam='B', FTHG=2,
                                 FTAG=1, season=2026, AvgCH=2.2, AvgCD=3.0, AvgCA=3.0))
        cutoff = pd.Timestamp('2026-07-26')
        same_date = past.iloc[:1].assign(Date=cutoff, HomeTeam='Later', FTHG=12)
        future = same_date.assign(Date=cutoff + pd.Timedelta(days=1), HomeTeam='Future')
        target = same_date.assign(HomeTeam='A', FTHG=3)
        return past, same_date, future, target, cutoff

    def test_strictly_prior_dates_for_both_models(self):
        past, same_date, future, target, cutoff = self.fixtures()
        seen = []
        def check(data):
            self.assertTrue((data.Date < cutoff).all())
            self.assertEqual(len(data), 25)
            seen.append(1)
        def app_forecast(data, *args, **kwargs):
            check(data)
            return (1.5, 1, 25, 25, 1.2, .8)
        def fit(data, day, teams):
            check(data)
            self.assertEqual(teams, ['A', 'B'])
            return lambda *args: (1.2, .8)
        scope = {"forecast_goals": app_forecast, "score_matrix": lambda *p: p,
                 "goal_outcomes": lambda _: np.array([.5, .3, .2])}
        history = pd.concat([past, target, same_date, future], ignore_index=True)
        with patch.object(benchmark, 'fit_ridge', fit):
            results = benchmark.evaluate(target, history, past, 30, scope)
        self.assertEqual(len(seen), 3)
        self.assertEqual(results.outcome.iloc[0], 0)
        self.assertAlmostEqual(results.poisson_ridge_loss.iloc[0], -np.log(.5))

    def test_output_prior_for_unknown_club(self):
        past, _, _, _, cutoff = self.fixtures()
        predict = benchmark.fit_ridge(past, cutoff, ['A', 'B', 'SeenInRoster'])
        np.testing.assert_allclose(predict('Unknown', 'B'), predict('SeenInRoster', 'B'))
        self.assertTrue((predict('X', 'Y') > 0).all())

    def test_bootstrap_delta_identical(self):
        dates = pd.date_range('2025-01-01', periods=6, freq='MS')
        rows = pd.DataFrame(dict(day=dates, zipybets_loss=1.0, model_loss=1.0))
        self.assertEqual(benchmark.bootstrap(rows, 'model'), [0.0, 0.0])
        self.assertIsNone(benchmark.bootstrap(rows.iloc[:4], 'model'))

    def test_empty_group_serializable(self):
        self.assertEqual(benchmark.summarize(pd.DataFrame(), benchmark.MODEL_NAMES), {'n': 0})


if __name__ == '__main__':
    unittest.main()
