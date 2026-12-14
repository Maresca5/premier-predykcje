import pandas as pd
import pytest

import app


def season(scope='HomeTeam', sample=8, metric='goals'):
    rows = []
    for i in range(64):
        game = dict(Date=pd.Timestamp('2026-09-01') + pd.Timedelta(days=i // 2),
                    HomeTeam='Other home', AwayTeam='Other away', FTHG=0, FTAG=0,
                    HC=None, AC=None, HY=0, AY=0)
        if i < sample:
            game[scope] = '<Alpha>'
            if metric == 'goals':
                game.update(FTHG=1, FTAG=1)
            else:
                game['HY' if scope == 'HomeTeam' else 'AY'] = 2
        rows.append(game)
    return pd.DataFrame(rows)


@pytest.mark.parametrize(('role','expected'), [('HomeTeam','U siebie'), ('AwayTeam','Na wyjeździe')])
def test_context_uses_matching_role_and_ignores_match_day(role, expected):
    df = season(role, metric='cards')
    # One missing club measurement is not a zero and a same-Warsaw-day match is excluded.
    df.loc[7, 'HY' if role == 'HomeTeam' else 'AY'] = None
    extra = df.iloc[[0, 0]].copy()
    extra['Date'] = [pd.Timestamp('2026-10-10'), pd.Timestamp('2026-10-11')]
    df = pd.concat([df, extra], ignore_index=True)
    teams = ('<Alpha>', 'Absent') if role == 'HomeTeam' else ('Absent', '<Alpha>')
    signals = app.match_context_signals(df, *teams, pd.Timestamp('2026-10-10 22:30'))
    assert len(signals) == 1
    club, event, scope, hits, n, league_hits, league_n, league_label, _ = signals[0]
    assert (club, event, scope, hits, n, league_hits, league_n) == (
        '<Alpha>', 'Co najmniej 2 żółte kartki dla klubu', expected, 8, 8, 8, 64)
    assert league_label == ('Gospodarze w lidze' if role == 'HomeTeam' else 'Goście w lidze')


def test_context_falls_back_to_combined_venue_but_suppresses_tiny_samples():
    df = season(sample=8)
    df.loc[:3, ['HomeTeam', 'AwayTeam']] = ['Other home', '<Alpha>']
    assert app.match_context_signals(df, '<Alpha>', 'Absent', pd.Timestamp('2026-11-01'))[0][1:5] == (
        'Obie drużyny strzelały', 'Dom i wyjazd', 8, 8)
    assert app.match_context_signals(df.iloc[1:], '<Alpha>', 'Absent', pd.Timestamp('2026-11-01')) == []


def test_context_checks_league_coverage_and_no_small_difference():
    df = season(sample=8)
    assert app.match_context_signals(df.iloc[:39], '<Alpha>', 'Absent', pd.Timestamp('2026-11-01')) == []
    df[['FTHG', 'FTAG']] = 1
    assert app.match_context_signals(df, '<Alpha>', 'Absent', pd.Timestamp('2026-11-01')) == []


def render_context_sample(status='TIMED'):
    from unittest.mock import patch
    from test_app import fixture

    df = season().replace({'<Alpha>': 'Alpha', 'Other home': 'Gamma', 'Other away': 'Beta'})
    df.loc[8:15, ['FTHG', 'FTAG']] = [1, 1]
    now = pd.Timestamp.today().normalize()
    df['Date'] = now - pd.Timedelta(days=40) + pd.to_timedelta(df.index // 2, unit='D')
    kickoff = (now + pd.Timedelta(days=2)).isoformat() + 'Z'
    matches = [fixture(status, kickoff)] if status else []
    if status == 'FINISHED':
        matches[0]['score'] = {'fullTime': {'home': 3, 'away': 2}}
    with patch.object(app, 'load_results', return_value=(df.reindex(columns=app.COLS), '')), \
            patch.object(app, 'load_fixtures', return_value=(matches, '')):
        app.main()


@pytest.mark.parametrize('status', ['TIMED', 'FINISHED', None])
def test_context_renders_in_match_or_manual_pair(status):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(f'from test_match_context import render_context_sample; render_context_sample({status!r})')
    at.run(timeout=25)
    assert not at.exception
    if status:
        assert any(tab.label == 'Kontekst' for tab in at.tabs)
    else:
        assert any(exp.label == 'Kontekst wybranej pary' for exp in at.expander)
    block = next(m.value for m in at.markdown if m.value.startswith('<div class="context-signals">'))
    assert 'Alpha · Obie drużyny strzelały' in block
    assert '8/8' in block and '16/64' in block
    assert 1 <= block.count('class="context-signal"') <= 2
