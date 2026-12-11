import unittest
from unittest.mock import patch

import pandas as pd

import app
from build_xg_pilot import totals


class ShotCoverage(unittest.TestCase):
    def test_one_value_per_tracked_shot_and_no_partial_sides(self):
        shots = pd.DataFrame({'shot_id':[1,2,3,4], 'match_id':1, 'team_id':[8,8,9,8],
                              'layer':['tracked','tracked','tracked','commentary'], 'xg':[0,.3,None,None]})
        stats = pd.DataFrame({'match_id':1,'team_id':[8,9],'layer':'feed','shots':[2,1]})
        self.assertEqual(totals(shots,stats).to_dict(), {(1,8):.3})
        self.assertTrue(totals(shots,stats.assign(shots=3)).empty)
        with self.assertRaises(ValueError):
            totals(pd.concat([shots,shots]),stats)

    def test_example_is_optional(self):
        with patch('pathlib.Path.read_text',side_effect=OSError):
            self.assertIn('niedostępny',app.xg_example_html.__wrapped__())
        self.assertIn('Tottenham', app.xg_example_html.__wrapped__())
