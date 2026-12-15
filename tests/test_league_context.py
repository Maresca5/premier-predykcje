import pandas as pd
from streamlit.testing.v1 import AppTest

import app
from test_app import sample_games


def threshold_view(missing_cards=False):
    games = sample_games()
    kickoff = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1))
    forecasts = app.match_forecasts(games, 'Alpha', 'Beta', kickoff, 30)
    if missing_cards:
        forecasts['Żółte kartki'] = None
    app.render_match_forecast(forecasts, 'Alpha', 'Beta', kickoff, league_results=games)


def test_league_threshold_excludes_same_day_future_and_incomplete_rows():
    league = pd.DataFrame({
        'Date': pd.to_datetime(['2026-12-10', '2026-12-11', '2026-12-11', '2026-12-12', '2026-12-13']),
        'HC': [4, 5, 6, 9, 9],
        'AC': [5, 5, None, 9, 9],
        'HY': [None] * 5,
        'AY': [None] * 5,
    })
    kickoff = pd.Timestamp('2026-12-12T14:00:00Z')
    assert app.league_threshold_counts(league, kickoff, ('HC', 'AC'), 10) == (1, 2)
    assert app.league_threshold_counts(league, kickoff, ('HC', 'AC'), 11) == (0, 2)
    assert app.league_threshold_counts(league, kickoff, ('HY', 'AY'), 4) == (0, 0)
    # 23:30 UTC is already the following calendar day in Warsaw.
    assert app.league_threshold_counts(
        league, pd.Timestamp('2026-12-11T23:30:00Z'), ('HC', 'AC'), 10
    ) == (1, 2)


def test_slider_updates_league_context_without_changing_model_chance():
    view = AppTest.from_string('from test_league_context import threshold_view\nthreshold_view()').run()
    assert not view.exception
    slider = next(x for x in view.select_slider if x.key.endswith('_Rzuty rożne'))
    slider.set_value(11).run()
    assert not view.exception
    games = sample_games()
    forecast = app.match_forecasts(games, 'Alpha', 'Beta', (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)), 30)
    model_chance = app.forecast_count_model('Rzuty rożne', forecast['Rzuty rożne']).sf(10)
    formatted = f'{model_chance:.1%}'.replace('.', ',')
    assert any('Over 10.5' in x.value and formatted in x.value for x in view.markdown)
    hits, sample = app.league_threshold_counts(games, (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)), ('HC', 'AC'), 11)
    assert any(f'{hits} z {sample} spotkań' in x.value for x in view.caption)


def test_over_tiles_agree_with_default_sliders_and_round_review():
    view = AppTest.from_string('from test_league_context import threshold_view\nthreshold_view()').run()
    assert not view.exception
    grid = next(x.value for x in view.markdown if 'class="stats-grid forecast-grid"' in x.value)
    games = sample_games()
    kickoff = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    forecasts = app.match_forecasts(games, 'Alpha', 'Beta', kickoff, 30)
    for label, threshold in [('Gole', 3), ('Rzuty rożne', 10), ('Żółte kartki', 4)]:
        line = f'Over {threshold - 0.5:.1f}'
        chance = f'{app.threshold_probability(label, forecasts[label], threshold):.1%}'.replace('.', ',')
        assert f'<small>{label}</small><strong class="over-line">{line}</strong><small>{chance} szans</small>' in grid
        slider = next(x for x in view.select_slider if x.key.endswith(f'_{label}'))
        assert slider.value == threshold
        assert line in slider.options
        assert any(f'<span>{line}</span><strong>{chance}' in x.value for x in view.markdown)
    assert sum('Oczekiwana liczba:' in x.value for x in view.caption) == 3
    next(x for x in view.select_slider if x.key.endswith('_Gole')).set_value(5).run()
    assert not view.exception
    assert any('<span>Over 4.5</span>' in x.value for x in view.markdown)
    assert next(x.value for x in view.markdown if 'class="stats-grid forecast-grid"' in x.value) == grid


def test_over_tile_keeps_missing_forecast_distinct_from_zero():
    view = AppTest.from_string('from test_league_context import threshold_view\nthreshold_view(True)').run()
    assert not view.exception
    grid = next(x.value for x in view.markdown if 'class="stats-grid forecast-grid"' in x.value)
    assert '<small>Żółte kartki</small><strong class="over-line">Over 3.5</strong><small>Brak danych</small>' in grid
    assert not any(x.key.endswith('_Żółte kartki') for x in view.select_slider)
