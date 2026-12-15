from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import app
from test_app import sample_games


def finished_statistics():
    games = sample_games()
    last = games.iloc[-1]
    row = SimpleNamespace(Gospodarz=last.HomeTeam, Gość=last.AwayTeam, Data=last.Date,
                          Wynik=f'{last.FTHG}:{last.FTAG}', Status='FINISHED')
    app.render_match_statistics(row, games, games[games.Date < last.Date], 30, 'finished')


def test_scheduled_match_uses_one_statistics_tab_with_preserved_history():
    view = AppTest.from_string("from test_app import render_sample\nrender_sample('TIMED')").run()
    assert not view.exception
    tabs = [tab.label for tab in view.get('tab')]
    assert tabs.count('Statystyki') == 1
    assert 'Historia' not in tabs
    assert '**Porównanie drużyn**' in [item.value for item in view.markdown]
    assert '**Ten mecz**' not in [item.value for item in view.markdown]
    expanders = [item.label for item in view.get('expander')]
    assert 'Rozkłady historyczne' in expanders
    assert 'Średnie ważone: dom i wyjazd' in expanders
    assert 'Wynik na tle modelu ligi' not in expanders
    metric = next(item for item in view.selectbox if item.label == 'Statystyka historyczna')
    assert metric.key.startswith('history_')
    metric.select('Rzuty rożne').run()
    assert not view.exception
    history = next(item.value for item in view.markdown if 'class="match-history-shares"' in item.value)
    assert 'Alpha<small>n = 32' in history and 'Beta<small>n = 32' in history
    assert 'class="history-track"' in history
    radio = next(item for item in view.radio if item.label == 'Ostatnie mecze przed spotkaniem')
    radio.set_value('Gospodarz u siebie / Gość na wyjeździe').run()
    assert not view.exception
    stats = next(tab for tab in view.get('tab') if tab.label == 'Statystyki')
    recent = [item.value for item in stats.markdown if '<div class="mini-match">' in item.value]
    assert len(recent) == 2
    assert '<small>Dom</small>' in recent[0] and '<small>Wyjazd</small>' not in recent[0]
    assert '<small>Wyjazd</small>' in recent[1] and '<small>Dom</small>' not in recent[1]


def test_finished_stats_display_actuals_before_historical_averages():
    view = AppTest.from_string('from test_match_statistics import finished_statistics\nfinished_statistics()').run()
    assert not view.exception
    markdown = [item.value for item in view.markdown]
    start = markdown.index('**Ten mecz**')
    assert '<b>Beta</b><b>Alpha</b>' in markdown[start + 1]
    assert '<b>5</b><span class="compare-name">Rzuty rożne</span><b>4</b>' in markdown[start + 1]
    assert start < markdown.index('**Porównanie drużyn**')
    assert 'Wynik na tle modelu ligi' in [item.label for item in view.get('expander')]


def test_comparison_does_not_replace_missing_with_zero():
    with patch.object(app.st, 'markdown') as markdown:
        app.render_stats_comparison('Alpha', 'Beta', [('Żółte kartki', 0, float('nan'))], decimals=0)
    assert '<b>0</b><span class="compare-name">Żółte kartki</span><b>—</b>' in markdown.call_args.args[0]
