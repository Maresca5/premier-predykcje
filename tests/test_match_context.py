import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app


def season(sample=16, metric='goals'):
    rows = []
    for i in range(160):
        game = dict(Date=pd.Timestamp('2026-07-12') + pd.Timedelta(days=i // 2),
                    HomeTeam=f'Team {i % 11}', AwayTeam=f'Club {i % 19}', FTHG=0, FTAG=0,
                    HC=None, AC=None, HY=0, AY=0)
        if i < sample:
            side = 'HomeTeam' if i % 2 == 0 else 'AwayTeam'
            game[side] = '<Alpha>'
            if metric == 'goals':
                game.update(FTHG=1, FTAG=1)
            else:
                game['HY' if side == 'HomeTeam' else 'AY'] = 2
        rows.append(game)
    return pd.DataFrame(rows)


def test_combined_sample_rest_excludes_every_club_game_and_future_dates():
    df = season()
    df.loc[15, 'FTAG'] = None
    extra = df.iloc[[0, 0, 0]].copy()
    extra['Date'] = pd.to_datetime(['2026-10-10', '2026-10-11', '2026-06-30'])
    df = pd.concat([df, extra], ignore_index=True)
    signals = app.match_context_signals(df, '<Alpha>', 'Absent', pd.Timestamp('2026-10-09 22:30'))
    assert signals == [('<Alpha>', 'Obie drużyny strzelały', 'Dom i wyjazd', 15, 15, 0, 144, 'Reszta ligi', 0., 1.)]
    assert app.match_context_signals(df.iloc[1:], '<Alpha>', 'Absent', pd.Timestamp('2026-10-09 22:30')) == []


def test_card_comparator_uses_one_role_only_per_game_and_matches_venue():
    df = season(metric='cards')
    # Club-only card rates differ, but total cards do not reach four.
    df.loc[0, 'HY'] = None
    signals = app.match_context_signals(df, 'Absent', '<Alpha>', pd.Timestamp('2026-11-01'))
    assert signals == [('<Alpha>', 'Co najmniej 2 żółte kartki dla klubu', 'Dom i wyjazd',
                        15, 15, 0, 144, 'Reszta ligi · wg miejsca', 0., 1.)]
    assert 0 < app._stratified_fisher([(7, 7, 1, 50), (8, 8, 1, 50)]) < .01


def test_undercount_missing_or_null_signals_do_not_appear():
    df = season()
    assert not app.match_context_signals(df.iloc[:39], '<Alpha>', 'Absent', pd.Timestamp('2026-11-01'))
    df[['FTHG', 'FTAG']] = 1
    assert not app.match_context_signals(df, '<Alpha>', 'Absent', pd.Timestamp('2026-11-01'))


def test_holm_rejects_weak_appearance_and_picks_at_most_one_per_side():
    assert app._holm_rejections(dict(a=.009, b=.012, c=.017, d=.025, e=.027)) == {'a','b'}
    # Raw p<.05 alone is not enough when examining multiple indicators.
    assert app._holm_rejections(dict(a=.011, b=.12, c=1., d=1., e=1.)) == set()
    df = season()
    df.loc[:15, ['FTHG','FTAG','HC','AC','HY','AY']] = [3, 1, 8, 4, 3, 2]
    df.loc[16:, ['HC','AC']] = [1, 1]
    result = app.match_context_signals(df, '<Alpha>', 'Absent', pd.Timestamp('2026-11-01'))
    assert len(result) == 1
    assert result[0][0] == '<Alpha>'


def render_context_sample(status='TIMED'):
    from unittest.mock import patch
    from test_app import fixture

    df = season()
    df['HomeTeam'] = df.HomeTeam.where(df.HomeTeam == '<Alpha>', 'Gamma').replace({'<Alpha>':'Alpha'})
    df['AwayTeam'] = df.AwayTeam.where(df.AwayTeam == '<Alpha>', 'Beta').replace({'<Alpha>':'Alpha'})
    now = pd.Timestamp.today().normalize()
    season_start = pd.Timestamp(now.year - (now.month < 7), 7, 1)
    kickoff_day = max(now + pd.Timedelta(days=2), season_start + pd.Timedelta(days=100))
    df['Date'] = kickoff_day - pd.Timedelta(days=95) + pd.to_timedelta(df.index // 2, unit='D')
    kickoff = kickoff_day.isoformat() + 'Z'
    matches = [fixture(status, kickoff)] if status else []
    if status == 'FINISHED':
        matches[0]['score'] = {'fullTime': {'home': 3, 'away': 2}}
    with patch.object(app, 'load_results', return_value=(df.reindex(columns=app.COLS), '')), \
            patch.object(app, 'load_fixtures', return_value=(matches, '')):
        app.main()


@pytest.mark.parametrize('status', ['TIMED', 'FINISHED', None])
def test_context_renders_in_match_or_manual_pair(status):
    at = AppTest.from_string(f'from test_match_context import render_context_sample; render_context_sample({status!r})')
    at.run(timeout=25)
    assert not at.exception
    if status:
        assert any(tab.label == 'Kontekst' for tab in at.tabs)
    else:
        assert any(exp.label == 'Kontekst wybranej pary' for exp in at.expander)
    block = next(m.value for m in at.markdown if m.value.startswith('<div class="context-signals">'))
    assert 'Alpha · Obie drużyny strzelały' in block
    assert '16/16' in block and '0/144' in block
    assert 1 <= block.count('class="context-signal"') <= 2


def test_context_empty_note_is_neutral():
    at = AppTest.from_string("import app; app.render_match_context_signals([])").run()
    assert not at.exception
    assert [c.value for c in at.caption] == ['Na razie bez wyraźnych różnic na tle ligi.']
