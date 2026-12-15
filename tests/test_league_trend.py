import pandas as pd
from streamlit.testing.v1 import AppTest

from app import LEAGUE_TRENDS, league_trend_summary


def season():
    return pd.DataFrame([
        ('Alpha', 'Beta', 2, 1, 7, 3, 3, 1),
        ('Beta', 'Alpha', 0, 0, 3, 2, 0, 1),
        ('Alpha', 'Gamma', 1, 0, None, 10, 0, 0),
        ('Gamma', 'Beta', None, None, 10, 10, 3, 3),
    ], columns=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HC', 'AC', 'HY', 'AY'])


def test_season_baseline_counts_matches_once_and_excludes_missing_not_zero():
    event = next(iter(LEAGUE_TRENDS))
    hits, valid, played, clubs = league_trend_summary(season(), ['Alpha', 'Beta', 'Gamma'], event)
    assert (hits, valid, played) == (1, 2, 3)
    assert clubs == [('Alpha', 1, 2), ('Beta', 1, 2), ('Gamma', 0, 0)]


def test_event_selection_preserves_valid_zero_values_and_changes_result():
    goals = league_trend_summary(season(), ['Alpha', 'Gamma'], 'Gole · Over 2.5')
    cards = league_trend_summary(season(), ['Alpha', 'Gamma'], 'Żółte kartki · Over 3.5')
    both = league_trend_summary(season(), ['Alpha', 'Gamma'], 'Obie drużyny strzelą')
    assert goals[:3] == cards[:3] == both[:3] == (1, 3, 3)
    assert cards[3][-1] == ('Gamma', 0, 1)
    assert league_trend_summary(season().drop(columns=['HY', 'AY']), ['Gamma'], 'Żółte kartki · Over 3.5') == (0, 0, 3, [('Gamma', 0, 0)])


def test_trends_view_shows_sample_filter_bars_and_details_against_league():
    view = AppTest.from_string("""
import pandas as pd
from app import render_league_trend
data = pd.DataFrame([
    ('<Alpha>', 'Beta', 2, 1, 6, 5, 0, 0),
    ('Beta', '<Alpha>', 0, 1, 2, 3, 1, 2),
], columns=['HomeTeam','AwayTeam','FTHG','FTAG','HC','AC','HY','AY'])
render_league_trend(pd.concat([data] * 4), ['<Alpha>', 'Beta', 'Gamma'], {}, 'E0')
""").run()
    assert not view.exception
    values = [item.value for item in view.markdown]
    assert any('50%</strong> · 4/8' in x for x in values)
    assert any('class="trend-fill"' in x and '&lt;Alpha&gt;' in x and '(4/8)' in x for x in values)
    assert any(item.label == 'Wszystkie kluby i liczebności' for item in view.expander)
    assert any('Brak danych' in x and 'Gamma' in x for x in values)
    view.selectbox(key='league_trend_event_E0').set_value('Żółte kartki · Over 3.5').run()
    assert not view.exception
    assert any('0%</strong> · 0/8' in item.value for item in view.markdown)
