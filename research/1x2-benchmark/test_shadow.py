from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import shadow


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.now = shadow.utc("2026-12-15T13:00:00Z")
        self.fixture = dict(id="premierleague:1", league="E0", home="City", away="Hull",
                            source="https://example.org/match", status="scheduled",
                            observed_utc="2026-12-15T12:50:00Z", kickoff_utc="2026-12-19T15:00:00Z")

    def test_freshness_and_utc(self):
        self.assertEqual(shadow.validate_fixture(self.fixture,self.now), self.fixture)
        for override in [dict(observed_utc="2026-12-14T12:59:59Z"),dict(kickoff_utc="2026-12-15T13:00:00Z"),
                         dict(kickoff_utc="2026-12-19T15:00:00"),dict(status="postponed")]:
            with self.assertRaises(ValueError):
                shadow.validate_fixture(dict(self.fixture, **override), self.now)

    def test_capture_time_filter(self):
        frame = pd.DataFrame(dict(Date=pd.to_datetime(["2026-12-14","2026-12-15","2026-12-18"]),
                                  HomeTeam=["City", "Hull", "City"], AwayTeam=["Hull", "City", "Hull"]))
        def inspect(past):
            self.assertEqual(len(past), 1)
            self.assertEqual(past.Date.max(), pd.Timestamp("2026-12-14"))
        def goals(past, *args, **kwargs):
            inspect(past)
            return (1.7,1.3,1,1,1.5,1.0)
        scope=dict(forecast_goals=goals, goal_outcomes=lambda *_: [.5,.3,.2], score_matrix=lambda *_: None)
        def ridge(past, *args):
            inspect(past)
            return lambda *_: [1.5,1.0]
        with patch.object(shadow.benchmark, "fit_ridge", ridge):
            predictors, n, through = shadow.forecast(self.fixture, scope, frame, self.now, 30)
        self.assertEqual((n, through), (1,"2026-12-14"))
        self.assertEqual(predictors["poisson_ridge"]["probabilities"]["home"], .5)

    def test_first_write_wins(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"row.json"
            shadow.write_once(p, {"first":1})
            with self.assertRaises(FileExistsError):
                shadow.write_once(p, {"second":2})
            self.assertIn("first",p.read_text())

    def test_expired_capture_never_writes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"row.json"
            with patch.object(shadow, "utc_now", lambda: self.now):
                with self.assertRaises(ValueError):
                    shadow.write_once(p, {}, not_after=self.now)
            self.assertFalse(p.exists())

    def test_score_requires_finished_exact_identity(self):
        record = {"schema":shadow.SCHEMA, "fixture":self.fixture, "captured_utc":shadow.stamp(self.now),
                  "models":{k:{"probabilities":dict(home=.5,draw=.3,away=.2)} for k in shadow.MODELS}}
        result = dict(self.fixture, observed_utc="2026-12-19T17:00:00Z", status="finished", home_goals=2, away_goals=1)
        later = shadow.utc("2026-12-19T17:01:00Z")
        self.assertAlmostEqual(shadow.score(record,result,later)["metrics"]["poisson_ridge"]["log_loss"],-np.log(.5))
        with self.assertRaises(ValueError):
            shadow.score(record,dict(result,id="premierleague:2"),later)
        with self.assertRaises(ValueError):
            shadow.score(record,dict(result,observed_utc="2026-12-19T14:59:59Z"),later)


if __name__ == "__main__":
    unittest.main()
