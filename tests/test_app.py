import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import app


def sample_games():
    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=45)
    return pd.DataFrame({
        'Date': pd.date_range(start, periods=32), 'HomeTeam': ['Alpha', 'Beta'] * 16,
        'AwayTeam': ['Beta', 'Alpha'] * 16, 'FTHG': [3, 1] * 16, 'FTAG': [1, 1] * 16,
        'HC': [7, 5] * 16, 'AC': [3, 4] * 16, 'HY': [1, 2] * 16, 'AY': [2, 3] * 16,
    }).reindex(columns=app.COLS)


def fixture(status='TIMED', kickoff='2026-09-10T12:00:00Z'):
    return {'id': 42, 'homeTeam': {'id': 1, 'name': 'Alpha'},
            'awayTeam': {'id': 2, 'name': 'Beta'}, 'matchday': 5, 'status': status, 'utcDate': kickoff}


def render_sample(status):
    kickoff = (pd.Timestamp.today().normalize() + pd.Timedelta(days=2)).isoformat() + 'Z'
    fixtures = [fixture(status, kickoff)] if status else []
    if status == 'FINISHED':
        fixtures[0]['score'] = {'fullTime': {'home': 3, 'away': 2}}
    with patch.object(app, 'load_results', return_value=(sample_games(), '')),             patch.object(app, 'load_fixtures', return_value=(fixtures, '')):
        app.main()


def render_round_sample():
    now = pd.Timestamp.now(tz='UTC')
    fixtures = [
        {**fixture('TIMED', (now - pd.Timedelta(days=40)).isoformat()), 'matchday': 8},
        {**fixture('TIMED', (now + pd.Timedelta(days=3)).isoformat()), 'id': 43, 'matchday': 16},
        {**fixture('TIMED', (now + pd.Timedelta(days=9)).isoformat()), 'id': 44, 'matchday': 17},
    ]
    with patch.object(app, 'load_results', return_value=(sample_games(), '')), \
            patch.object(app, 'load_fixtures', return_value=(fixtures, '')):
        app.main()


class AppTests(unittest.TestCase):
    def test_mobile_forecast_content_and_startup(self):
        for status in ('TIMED', 'FINISHED', None):
            with self.subTest(status=status):
                test = AppTest.from_string(
                    f'from test_app import render_sample\nrender_sample({status!r})'
                ).run(timeout=25)
                self.assertFalse(test.exception)
                self.assertEqual(len(test.get('plotly_chart')), 4)
                markup = '\n'.join(item.value for item in test.markdown if '<style>' not in item.value)
                self.assertIn('forecast-grid', markup)
                self.assertIn(f'<strong>{app.BTTS_LABEL}</strong>', markup)
                self.assertEqual('class="card-btts"' in markup, status == 'TIMED')
                if status == 'TIMED':
                    self.assertEqual(markup.count('Football data provided by the Football-Data.org API'), 1)
                    self.assertIn('Tabela przed meczem', markup)
                    self.assertIn('Najczęstszy dokładny wynik', markup)
                    self.assertNotIn('match-summary-bottom', markup)
                elif status == 'FINISHED':
                    self.assertIn('3:2<small>Wynik końcowy', markup)
                    self.assertNotIn('class="card-chances-label"', markup)
                    self.assertNotIn('class="exact-score"', markup)
                else:
                    self.assertNotIn('class="card-chances-label"', markup)
                self.assertNotIn('range-chip', markup)
                self.assertEqual(markup.count('Typowy zakres:'), 3)
                self.assertIn('Okres danych ligowych', markup)

    def test_match_day_heading(self):
        today = pd.Timestamp('2026-12-10').date()
        for utc, expected in [('2026-12-09 23:00', 'Dzisiaj · czwartek, 10.12'),
                              ('2026-12-10 23:00', 'Piątek · 11.12'),
                              ('2026-06-01 22:00', 'Wtorek · 02.06'),
                              ('2026-12-31 23:00', 'Piątek · 01.01.2027'),
                              ('2025-12-10 12:00', 'Środa · 10.12.2025')]:
            day = app.warsaw_time(pd.Timestamp(utc)).date()
            self.assertEqual(app.match_day_heading(day, today), expected)

    def test_warsaw_midnight_and_dst(self):
        for utc, local in [('2026-06-01 22:00', '02 00:00 CEST'), ('2026-12-01 22:00', '01 23:00 CET')]:
            self.assertEqual(app.warsaw_time(pd.Timestamp(utc)).strftime('%d %H:%M %Z'), local)

    def test_odds_cards_share_league_fetch_and_require_matching_fixture(self):
        kickoff = (pd.Timestamp.today().normalize() + pd.Timedelta(days=2)).isoformat() + 'Z'
        first = fixture(kickoff=kickoff)
        reverse = {**first, 'id': 43, 'homeTeam': first['awayTeam'], 'awayTeam': first['homeTeam']}
        quote = {'commence_ts': kickoff, 'odds_h': 1.91, 'odds_d': 3.27, 'odds_a': 4.23}
        app._market_fetch.clear()
        with patch.dict(app.os.environ, {'ODDS_API_KEY': 'fixture-only'}), \
                patch('odds_api.fetch_odds', return_value={'ok': True}) as fetch, \
                patch('odds_api.get_cached_odds', return_value={('Alpha', 'Beta'): quote}), \
                patch.object(app, 'load_results', return_value=(sample_games(), '')), \
                patch.object(app, 'load_fixtures', return_value=([first, reverse], '')):
            test = AppTest.from_string('import app; app.main()').run(timeout=30)
            self.assertFalse(test.exception)
            cards = [m.value for m in test.markdown if m.value.startswith('<div class="match-card"><div class="match-line">')]
            self.assertEqual(len(cards), 2)
            self.assertIn('role="group" aria-label="Szanse i kursy"', cards[0])
            self.assertNotIn('>Kursy 1X2<', cards[0])
            self.assertIn('<small>Kurs 1,91</small>', cards[0])
            self.assertIn('<small>Remis</small>', cards[0])
            self.assertIn('<small>Goście</small>', cards[0])
            self.assertNotIn('<small>Kurs ', cards[1])
            self.assertIn('Szanse modelu', cards[1])
            self.assertEqual(len([b for b in test.button if b.label == '↻ Odśwież kursy ligi']), 1)
            test.button(key='odds_E0').click().run(timeout=30)
            self.assertFalse(test.exception)
            fetch.assert_called_once()
        app._market_fetch.clear()

    def test_upcoming_card_orders_score_after_odds_and_handles_displayed_ties(self):
        for chances, leaders in [((.399,.201,.400), 0), ((.17,.26,.57), 1)]:
            with patch.object(app, 'goal_outcomes', return_value=chances):
                test = AppTest.from_string("from test_app import render_sample; render_sample('TIMED')").run(timeout=30)
                self.assertFalse(test.exception)
                card = next(m.value for m in test.markdown if m.value.startswith('<div class="match-card"><div class="match-line">'))
                self.assertLess(card.index('Szanse modelu'), card.index('Najczęstszy dokładny wynik'))
                self.assertEqual(card.count('class="leading-outcome"'), leaders)
                self.assertIn('class="exact-score-value"', card)
                self.assertIn('<small class="card-chances-label">Szanse modelu</small>', card)
                self.assertIn('% szans</small>', card)
                self.assertIn('crests.football-data.org/1.png', card)
                self.assertIn('crests.football-data.org/2.png', card)

    def test_market_failure_keeps_forecast_and_caches_retry(self):
        app._market_fetch.clear()
        with patch.dict(app.os.environ, {'ODDS_API_KEY': 'fixture-only'}), \
                patch('odds_api.fetch_odds', side_effect=RuntimeError('private-detail')) as fetch:
            test = AppTest.from_string("from test_app import render_sample; render_sample('TIMED')").run(timeout=30)
            test.button(key='odds_E0').click().run(timeout=30)
            self.assertFalse(test.exception)
            self.assertTrue(any('Najczęstszy dokładny wynik' in item.value for item in test.markdown))
            self.assertTrue(any('Kursy ligi niedostępne' in item.value for item in test.caption))
            self.assertFalse(any('private-detail' in item.value for item in test.caption))
            fetch.assert_called_once()
        app._market_fetch.clear()

    def test_match_view_reads_actual_saved_forecast(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as directory, patch.dict(app.os.environ, {'ZIPYBETS_FORECAST_DB': str(Path(directory) / 'matches.db')}):
            for status in ('TIMED', 'FINISHED'):
                test = AppTest.from_string(f'from test_app import render_sample\nrender_sample({status!r})').run(timeout=30)
                self.assertFalse(test.exception)
            archived = [table.value for table in test.dataframe if 'Przed meczem' in table.value.columns]
            self.assertEqual(len(archived), 1)
            self.assertEqual(archived[0].iloc[0]['Po meczu'], '3:2')
            self.assertIn('%', archived[0].iloc[0]['Przed meczem'])

    def test_first_prematch_observation_survives_reopen(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from forecast_store import observation
        future = (pd.Timestamp.now(tz='UTC') + pd.Timedelta(days=1)).strftime('%Y-%m-%dT%H:%M:%S.000Z')
        past = '2000-01-01T12:00:00.000Z'
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'forecasts.sqlite'
            first = observation(path, 'PL/1', future, {'Gole': [1.0, 2.0]})
            self.assertLess(first[0], future)
            self.assertEqual(observation(path, 'PL/1', future, {'Gole': [4, 4]}), first)
            self.assertEqual(observation(path, 'PL/1', future), first)
            self.assertIsNone(observation(path, 'PL/2', past, {'Gole': [1, 1]}))
            self.assertIsNone(observation(path, 'PL/1', past))

    def test_compact_standings_escape_club_names_and_skip_missing_crests(self):
        standings = app.table(sample_games(), ['Alpha', 'Beta']).replace({'Alpha': 'A & B', 'Beta': '<Club>'})
        with patch.object(app.st, 'markdown') as render:
            app.compact_standings(standings, ids={'A & B': 7})
        html = render.call_args.args[0]
        self.assertEqual(html.count('<img '), 1)
        self.assertEqual(html.count('<th scope="col">'), 5)
        self.assertIn('7.png', html)
        self.assertIn('A &amp; B', html)
        self.assertIn('&lt;Club&gt;', html)

    def test_team_history_headers_and_sparse_distribution(self):
        games = sample_games()
        with patch.object(app.st, 'markdown') as render:
            app.club_statistics(games, 'Alpha', 30)
            html = render.call_args.args[0]
            self.assertEqual(html.count('<th>'), 3)
            self.assertNotIn('Miejsce', html)
            app.display_distribution(games.assign(HC=1, AC=41), 'Alpha', 'Rzuty rożne')
            bars = render.call_args.args[0]
            self.assertIn('>41</span>', bars)
            self.assertEqual(bars.count('50.0%'), 2)
        with patch.object(app.st, 'caption') as caption:
            app.display_distribution(games.assign(HC=None, AC=None), 'Alpha', 'Rzuty rożne')
            caption.assert_called_once_with('Brak danych dla tej statystyki.')

    def test_match_history_shares_distinguish_missing_and_zero(self):
        games = sample_games().iloc[:2].copy()
        games['HC'] = [0, 2]
        games['AC'] = [np.nan, 1]
        with patch.object(app.st, 'selectbox', return_value='Rzuty rożne'), patch.object(app.st,'markdown') as render:
            app.render_history_charts(games, 'Alpha', 'Beta', 'test')
            html = render.call_args.args[0]
            for text in ('50,0%', '100,0%', '0,0%', 'n = 1', 'n = 2', 'scope="row">0'):
                self.assertIn(text, html)
            app.render_history_charts(games, 'Alpha', 'Missing', 'test')
            self.assertIn('Brak danych · n = 0', render.call_args.args[0])
            self.assertIn('<td>—</td>', render.call_args.args[0])

    def test_recent_filter_precedes_limit(self):
        games = sample_games()
        home = app.recent_table(games, 'Alpha', venue='Dom')
        self.assertEqual(len(home), 5)
        self.assertEqual(home.Miejsce.tolist(), ['Dom'] * 5)
        self.assertTrue(set(home.Data) - set(app.recent_table(games, 'Alpha').Data))
        self.assertTrue(pd.to_datetime(home.Data, dayfirst=True).is_monotonic_decreasing)
        with patch.object(app.st, 'caption') as caption:
            app.render_recent(games.iloc[:1], 'Alpha', 'Dom')
            caption.assert_called_with('Liczba dostępnych meczów: 1')
            app.render_recent(games.iloc[:1], 'Alpha', 'Wyjazd')
            caption.assert_called_with('Brak rozegranych meczów dla tego wyboru.')

    def test_threshold_changes_probability_in_manual_view(self):
        test = AppTest.from_string('from test_app import render_sample\nrender_sample(None)').run()
        def chance():
            line = next(m.value for m in test.markdown if 'class="compact-prob"' in m.value)
            return line.split('<strong>')[1].split('</strong>')[0]
        initial = chance()
        next(s for s in test.select_slider if 'Gole' in s.key).set_value(5).run()
        self.assertFalse(test.exception)
        self.assertLess(float(chance()[:-1].replace(',', '.')), float(initial[:-1].replace(',', '.')))

    def test_la_liga_opens_at_nearest_future_round(self):
        test = AppTest.from_string('from test_app import render_round_sample\nrender_round_sample()')
        test.run()
        self.assertEqual([select.label for select in test.sidebar.selectbox], ['Liga'])
        self.assertFalse(test.sidebar.text_input)
        self.assertFalse(test.sidebar.button)
        next(select for select in test.selectbox if select.label == 'Kolejka').set_value(8).run()
        test.sidebar.selectbox[0].set_value('La Liga').run()
        self.assertFalse(test.exception)
        self.assertEqual(next(select for select in test.selectbox if select.label == 'Kolejka').value, 16)
        self.assertTrue(any('Zipybets · La Liga' in item.value for item in test.markdown))

    def test_round_selection_survives_default_change_league_switch_and_option_removal(self):
        test = AppTest.from_string("""
from test_app import app, render_round_sample, patch
import streamlit as st
original = app.render_round
def render(schedule, *args):
    if st.session_state.get('remove'):
        schedule = schedule[schedule.Kolejka != 8]
    original(schedule, *args)
with patch.object(app, 'render_round', render), patch.object(app, 'default_round', return_value=st.session_state.get('automatic', 16)):
    render_round_sample()
""").run(timeout=30)
        def selected():
            self.assertFalse(test.exception)
            return next(s for s in test.selectbox if s.label == 'Kolejka')
        self.assertEqual(selected().value, 16)
        selected().set_value(8).run()
        test.session_state['automatic'] = 17
        test.run()
        self.assertEqual(selected().value, 8)
        test.sidebar.selectbox[0].set_value('La Liga').run()
        self.assertEqual(selected().value, 17)
        test.sidebar.selectbox[0].set_value('Premier League').run()
        self.assertEqual(selected().value, 8)
        test.session_state['remove'] = True
        test.run()
        self.assertEqual(selected().value, 17)

    def test_same_pair_and_kickoff_independent_sliders(self):
        test = AppTest.from_string("""
from test_app import app, fixture, sample_games, pd, patch
date = (pd.Timestamp.today().normalize() + pd.Timedelta(days=2)).isoformat() + 'Z'
games = [dict(fixture(kickoff=date), id=i) for i in [42,43]]
with patch.object(app,'load_results',return_value=(sample_games(),'')), patch.object(app,'load_fixtures',return_value=(games,'')):
    app.main()
""").run(timeout=30)
        self.assertFalse(test.exception)
        self.assertEqual(len(test.select_slider), 6)
        test.select_slider(key='threshold_fixture_42_Rzuty rożne').set_value(12).run()
        self.assertFalse(test.exception)
        self.assertEqual(test.select_slider(key='threshold_fixture_42_Rzuty rożne').value, 12)
        self.assertEqual(test.select_slider(key='threshold_fixture_43_Rzuty rożne').value, 10)

    def test_paused_fixture_without_id_has_sliders_and_no_odds(self):
        with patch.object(app, 'league_market') as load_odds:
            test = AppTest.from_string("""
from test_app import app, fixture, sample_games, pd, patch
future = (pd.Timestamp.today().normalize() + pd.Timedelta(days=2)).isoformat() + 'Z'
with patch.object(app,'load_results',return_value=(sample_games(),'')), patch.object(app,'load_fixtures',return_value=([dict(fixture('PAUSED', future), id=None)],'')):
    app.main()
""").run(timeout=30)
            self.assertFalse(test.exception)
            self.assertTrue(any('Przerwa' in m.value for m in test.markdown))
            self.assertEqual(len(test.select_slider), 3)
            load_odds.assert_not_called()

    def test_aware_warsaw_handles_offsets_and_indexes(self):
        dates = pd.DatetimeIndex(['2026-01-01 23:00', '2026-07-01 22:00'])
        for values in [dates, dates.tz_localize('UTC').tz_convert('America/New_York')]:
            self.assertEqual(app.warsaw_time(values).strftime('%d %H:%M %Z').tolist(),
                             ['02 00:00 CET', '02 00:00 CEST'])
            for value in values:
                self.assertEqual(app.warsaw_time(value).hour, 0)

    def test_finished_repeats_require_identifiable_csv_match(self):
        source = app.clean_results(pd.DataFrame([dict(Date='10/09/2026', HomeTeam='Alpha',
               AwayTeam='Beta', FTHG=1, FTAG=0, HC=6)]), 2026)
        first = dict(fixture('FINISHED'), score={'fullTime': {'home':1,'away':0}})
        second = dict(first, id=43, utcDate='2026-10-01T12:00:00Z')
        for csv in [source, source.iloc[:0]]:
            merged, *_ = app.merge_fixtures(csv, [first, second])
            self.assertEqual(len(merged), 2)
            if len(csv):
                self.assertEqual(merged.iloc[0].HC, 6)
        shifted = source.assign(Date=pd.Timestamp('2026-09-11'))
        merged, *_ = app.merge_fixtures(shifted, [first, second])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged.iloc[0].HC, 6)

    def test_rescheduled_fixture_and_missing_date(self):
        current = sample_games()
        broken = {**fixture(kickoff=None), 'id': 43}
        _, schedule, _, _ = app.merge_fixtures(
            current, [fixture('POSTPONED', '2026-09-01T12:00:00Z'), fixture(), broken]
        )
        self.assertEqual(len(schedule), 1)
        self.assertEqual(schedule.iloc[0].Data, pd.Timestamp('2026-09-10 12:00'))

    def test_postponement_passes_through_provider_filter(self):
        matches = [fixture('POSTPONED', None), fixture()]
        for match in matches:
            match['season'] = {'startDate': '2026-08-01'}
        with patch.object(app.requests, 'get') as get:
            get.return_value.json.return_value = {'matches': matches}
            loaded, notice = app.load_fixtures.__wrapped__('PL', 2026, 'test-key')
        self.assertEqual(notice, '')
        self.assertEqual(loaded, [matches[1]])

    def test_aliases_do_not_resolve_conflicting_team_names(self):
        roster = {'Man United', 'Man City'}
        self.assertEqual(app.match_name(['Manchester United FC', 'Man Utd'], roster), 'Man United')
        self.assertIsNone(app.match_name(['Manchester United FC', 'Manchester City FC'], roster))

    def test_new_club_has_no_invented_forecast(self):
        current = sample_games()
        match = {**fixture(), 'homeTeam': {'id': 99, 'name': 'New Club'}}
        merged, schedule, roster, missing = app.merge_fixtures(current, [match])
        self.assertIn('New Club', roster)
        self.assertEqual(missing, [(99, 'New Club')])
        row = schedule.iloc[0]
        forecasts = app.match_forecasts(merged, row.Gospodarz, row.Gość,
                                        current.Date.max() + pd.Timedelta(days=1), 30)
        self.assertTrue(all(value is None for value in forecasts.values()))

    def test_provider_aliases_restore_forecasts_in_new_leagues(self):
        for home, away, full_home, full_away in (
            ('QPR', 'Preston', 'Queens Park Rangers FC', 'Preston North End FC'),
            ('Nijmegen', 'For Sittard', 'NEC Nijmegen', 'Fortuna Sittard'),
            ('Sp Lisbon', 'Guimaraes', 'Sporting Clube de Portugal', 'Vitória SC'),
        ):
            current = sample_games().replace({'Alpha': home, 'Beta': away})
            date = current.Date.max() + pd.Timedelta(days=1)
            match = fixture(kickoff=date.isoformat() + 'Z')
            match['homeTeam']['name'], match['awayTeam']['name'] = full_home, full_away
            _, schedule, _, missing = app.merge_fixtures(current, [match])
            self.assertFalse(missing)
            row = schedule.iloc[0]
            self.assertEqual((row.Gospodarz, row.Gość), (home, away))
            self.assertTrue(all(v is not None for v in
                                app.match_forecasts(current, row.Gospodarz, row.Gość, date, 30).values()))

    def test_unknown_names_require_three_independent_result_dates(self):
        current = sample_games()
        fixtures = []
        for i, row in enumerate(current.iloc[::2].head(3).itertuples()):
            match = fixture('FINISHED', row.Date.isoformat() + 'Z')
            match.update(id=i, score={'fullTime': {'home': row.FTHG, 'away': row.FTAG}})
            match['homeTeam']['name'] = 'Unknown home'
            match['awayTeam']['name'] = 'Unknown away'
            fixtures.append(match)
        self.assertEqual(len(app.merge_fixtures(current, fixtures[:2])[3]), 2)
        _, schedule, _, missing = app.merge_fixtures(current, fixtures)
        self.assertFalse(missing)
        self.assertEqual(set(schedule.Gospodarz), {'Alpha'})

    def test_partial_csv_and_api_only_result(self):
        bare = pd.DataFrame([{'Date': '10/09/2026', 'HomeTeam': 'Alpha', 'AwayTeam': 'Beta',
                              'FTHG': 0, 'FTAG': 2}])
        current = app.clean_results(bare, 2026)
        match = {**fixture('FINISHED'), 'score': {'fullTime': {'home': 0, 'away': 2}}}
        for source in (current, current.iloc[:0]):
            merged, _, _, _ = app.merge_fixtures(source, [match])
            self.assertEqual(len(merged), 1)
            self.assertEqual(merged.iloc[0].FTHG, 0)
            self.assertTrue(merged[['HC', 'AC', 'HY', 'AY']].isna().all().all())

    def test_missing_stats_differ_from_zero(self):
        current = sample_games()
        date = current.Date.max() + pd.Timedelta(days=1)
        self.assertIsNone(app.forecast_counts(current.assign(HC=None), 'Alpha', 'Beta', date, 30, ('HC', 'AC')))
        result = app.forecast_counts(current.assign(HC=0, AC=0), 'Alpha', 'Beta', date, 30, ('HC', 'AC'))
        self.assertEqual(result[:2], (0, 0))

    def test_corner_distribution_excludes_future_and_preserves_mean(self):
        games = sample_games()
        date = games.Date.max() + pd.Timedelta(days=1)
        games.loc[games.index[::4], 'HC'] = 20
        estimate = app.forecast_counts(games, 'Alpha', 'Beta', date, 30, ('HC', 'AC'))
        future = games.iloc[[0]].assign(Date=date, HC=100, AC=100)
        self.assertEqual(estimate, app.forecast_counts(
            pd.concat([games, future], ignore_index=True), 'Alpha', 'Beta', date, 30, ('HC', 'AC')))
        mean = sum(estimate[:2])
        self.assertIsNotNone(estimate[6])
        model = app.count_distribution(mean, estimate[6])
        self.assertAlmostEqual(model.mean(), mean)
        self.assertGreater(model.var(), mean)
        self.assertAlmostEqual(float(np.sum(model.pmf(np.arange(16))) + model.sf(15)), 1.0)

    def test_typical_range_has_the_displayed_probability(self):
        for rate, dispersion in [(0, None), (4.0, None), (10.4, 12.0)]:
            with self.subTest(rate=rate, dispersion=dispersion):
                model = app.count_distribution(rate, dispersion)
                lower, upper, chance = app.typical_count_range(model)
                self.assertGreaterEqual(lower, 0)
                self.assertGreaterEqual(upper, lower)
                self.assertGreaterEqual(chance, 0.70 - 1e-12)
                self.assertAlmostEqual(chance, sum(model.pmf(range(lower, upper + 1))))
                self.assertIn(f'{chance:.1%}', app.format_typical_range(model))

    def test_goal_range_uses_joint_score_probabilities(self):
        matrix = app.score_matrix(1.7, 0.9)
        model = app.goal_total_distribution(matrix)
        lower, upper, probability = app.typical_count_range(model)
        totals = np.indices(matrix.shape).sum(axis=0)
        self.assertAlmostEqual(probability, matrix[(lower <= totals) & (totals <= upper)].sum())
        self.assertAlmostEqual(float(model.pmf(np.arange(8)).sum() + model.sf(7)), 1.0)

    def test_provider_without_key_or_network(self):
        with patch.object(app.requests, 'get', side_effect=app.requests.ConnectionError('offline')) as get:
            self.assertEqual(app.load_fixtures.__wrapped__(2021, 2026, '')[0], [])
            get.assert_not_called()
            self.assertEqual(app.load_fixtures.__wrapped__(2021, 2026, 'test-key')[0], [])
            results, message = app.load_results.__wrapped__('E0', 2026)
            self.assertTrue(results.empty)
            self.assertTrue(message)
            self.assertEqual(get.call_count, 2)


if __name__ == '__main__':
    unittest.main()
