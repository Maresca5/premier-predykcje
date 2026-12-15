import unittest
from unittest.mock import patch
import pandas as pd
from streamlit.testing.v1 import AppTest
import app
from test_app import sample_games, fixture


def render_review_sample():
    games = sample_games()
    now = pd.Timestamp.now(tz='UTC')
    matches = [fixture('TIMED', (now+pd.Timedelta(days=1)).isoformat()),
               {**fixture('FINISHED', (now-pd.Timedelta(days=1)).isoformat()),'id':43,
                'score':{'fullTime':{'home':1,'away':0}}},
               {**fixture('POSTPONED', (now+pd.Timedelta(days=2)).isoformat()),'id':44},
               {**fixture('IN_PLAY', (now-pd.Timedelta(minutes=10)).isoformat()),'id':45}]
    current,schedule,_,_=app.merge_fixtures(games,matches)
    with patch.object(app,'league_market',return_value=None) as market, \
            patch.object(app,'render_match') as cards, \
            patch.object(app,'match_forecasts',wraps=app.match_forecasts) as forecasts:
        app.render_round(schedule,current,games,app.table(current,['Alpha','Beta']),30,'E0',2026)
        assert forecasts.call_count==1
        assert market.call_count==1
        assert len(cards.call_args_list)==4
        assert sum(c.kwargs['forecasts'] is not None for c in cards.call_args_list)==1


class ReviewTests(unittest.TestCase):
    def test_same_distributions_and_missing(self):
        estimates=app.match_forecasts(sample_games(),'Alpha','Beta',pd.Timestamp.now()+pd.Timedelta(days=1),30)
        for label,threshold in app.ROUND_THRESHOLDS.values():
            estimate=estimates[label]
            model=app.goal_total_distribution(app.score_matrix(*estimate[:2])) if label=='Gole' else app.forecast_count_model(label,estimate)
            expected = app.score_matrix(*estimate[:2])[1:, 1:].sum() if threshold is None else model.sf(threshold - 1)
            self.assertEqual(app.threshold_probability(label, estimate, threshold), float(expected))
            self.assertIsNone(app.threshold_probability(label,None,threshold))
        self.assertEqual(app.threshold_probability('Żółte kartki',(0,0),4),0)

    def test_apptest_scope_selection_and_shared_forecasts(self):
        test=AppTest.from_string('from test_round_review import render_review_sample\nrender_review_sample()').run()
        self.assertFalse(test.exception)
        self.assertFalse(test.expander[0].proto.expanded)
        def markup():
            return next(x.value for x in test.markdown if 'round-review' in x.value)
        first=markup()
        for option in app.ROUND_THRESHOLDS:
            test.selectbox[1].select(option).run()
            self.assertFalse(test.exception)
            self.assertEqual(markup().count('<span>Alpha</span>'),1)
            self.assertEqual(markup().count('<span>Beta</span>'),1)
            self.assertEqual(markup().count('crests.football-data.org/'),2)
        self.assertNotEqual(first,markup())
        self.assertEqual(test.selectbox[0].value,5)

    def test_missing_zero_and_escaping(self):
        games=pd.DataFrame([dict(Gospodarz='<A>',Gość='B',HomeID=None,AwayID=27)])
        for estimate,expected in [(None,'Brak danych'),((0,0),'0,0%')]:
            with patch.object(app.st,'selectbox',return_value='Żółte kartki · Over 3.5'),patch.object(app.st,'markdown') as html:
                app.render_round_review(games,{0:{'Żółte kartki':estimate}},'test')
                self.assertIn(expected,html.call_args.args[0])
                self.assertIn('&lt;A&gt;',html.call_args.args[0])

    def test_rank_by_raw_probability_stable_and_missing_last(self):
        games = pd.DataFrame([
            dict(Gospodarz=name, Gość='Guest', HomeID=None, AwayID=27)
            for name in ['Missing', 'Zero', 'Early', 'Higher', 'Tied']
        ])
        values = [None, 0, .4441, .4442, .4441]
        forecasts = {i: {'Gole': chance} for i, chance in enumerate(values)}
        with patch.object(app.st, 'selectbox', return_value='Gole · Over 2.5'), \
                patch.object(app, 'threshold_probability', side_effect=lambda label, estimate, threshold: estimate), \
                patch.object(app.st, 'markdown') as html:
            app.render_round_review(games, forecasts, 'test')
        markup = html.call_args.args[0]
        self.assertEqual(list(app.ROUND_THRESHOLDS), [
            'Gole · Over 2.5', 'Rzuty rożne · Over 9.5', 'Żółte kartki · Over 3.5', app.BTTS_LABEL,
        ])
        order = [markup.index(f'<span>{name}</span>') for name in ['Higher', 'Early', 'Tied', 'Zero', 'Missing']]
        self.assertEqual(order, sorted(order))

    def test_no_eligible_matches(self):
        with patch.object(app.st,'caption') as caption,patch.object(app.st,'selectbox') as selector:
            app.render_round_review(pd.DataFrame(),{},'empty')
            selector.assert_not_called()
            self.assertIn('Brak nadchodzących',caption.call_args.args[0])


if __name__=='__main__':
    unittest.main()

def test_btts_uses_joint_matrix_and_only_completed_prior_rows():
    import numpy as np
    matrix = np.array([[.15, .20], [.25, .40]])
    assert app.btts_chance(matrix) == '40,0%'
    assert app.btts_chance(None) == 'Brak danych'
    df = pd.DataFrame({
        'Date': pd.to_datetime(['2026-12-12', '2026-12-13', '2026-12-14', '2026-12-15', '2026-12-16']),
        'FTHG': [3, 0, 1, 1, 2],
        'FTAG': [1, 4, None, 1, 2],
    })
    assert app.league_threshold_counts(df, pd.Timestamp('2026-12-15 18:00Z'), ('FTHG', 'FTAG'), None) == (1, 2)
