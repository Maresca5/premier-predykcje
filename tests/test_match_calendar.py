from datetime import date
from unittest.mock import Mock, patch

import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

import app


def game(fid, kickoff, league='PL', status='TIMED'):
    return {'id': fid, 'utcDate': kickoff, 'competition': {'code': league}, 'status': status,
            'homeTeam': {'shortName': '<Home>'}, 'awayTeam': {'name':'Away'}}


def test_calendar_respects_warsaw_day_edges_and_only_supported_competitions():
    day = date(2026, 12, 31)
    first = game(1, '2026-12-30T23:15:00Z')
    fixtures = [
        game(0, '2026-12-30T22:59:59Z'), first, first,
        game(2, '2026-12-31T23:00:00Z', 'PD', 'SCHEDULED'),
        game(3, '2027-01-01T22:59:59Z', 'ELC', 'FINISHED'),
        game(4, '2027-01-01T23:00:00Z'), game(5, '2027-01-01T10:00:00Z', 'CL'),
        game(6, None), {'id': 9, 'competition': 'bad'},
    ]
    rows = app.calendar_rows(fixtures, day)
    assert [(row[0].isoformat(), row[2], row[5]) for row in rows] == [
        ('2026-12-31','Premier League','00:15'),
        ('2027-01-01','La Liga','Godzina do potwierdzenia'),
        ('2027-01-01','Championship','23:59'),
    ]


def test_calendar_single_global_api_request_shared_cache_and_graceful_error():
    day = date(2026, 12, 31)
    app.load_match_calendar.clear()
    response = Mock()
    response.json.return_value = {'matches':[game(1,'2026-12-31T23:00:00Z')]}
    with patch.object(app.requests, 'get', return_value=response) as http:
        assert len(app.load_match_calendar(day,'test-token')[0]) == 1
        assert len(app.load_match_calendar(day,'test-token')[0]) == 1
        http.assert_called_once()
        (url,), kwargs = http.call_args
        assert url == 'https://api.football-data.org/v4/matches'
        assert kwargs['params']['dateFrom'] == '2026-12-30'
        assert kwargs['params']['dateTo'] == '2027-01-02'
        assert set(kwargs['params']['competitions'].split(',')) == set(app.LEAGUE_ICONS.values())
    app.load_match_calendar.clear()
    with patch.object(app.requests,'get', side_effect=requests.exceptions.Timeout('redact-token')) as http:
        no_key, msg1 = app.load_match_calendar(day,'')
        assert not no_key and msg1 and not http.called
        no_rows, msg2 = app.load_match_calendar(day,'test-token')
        assert not no_rows and msg2 and 'redact-token' not in msg2
    app.load_match_calendar.clear()


def render_calendar_sample():
    day = pd.Timestamp.now(tz='Europe/Warsaw').date()
    state = app.st.session_state
    state['calls'] = state.get('calls', 0)
    def load(day_value, token):
        state['calls'] += 1
        return app.calendar_rows([game(99, f'{day}T12:00:00Z')], day), ''
    with patch.object(app, 'load_match_calendar', side_effect=load):
        app.render_match_calendar('mock')


def test_calendar_app_does_not_fetch_until_button_clicked_or_on_other_reruns():
    view = AppTest.from_string('from test_match_calendar import render_calendar_sample; render_calendar_sample()').run()
    assert not view.exception and view.session_state['calls'] == 0
    assert any(exp.label == 'Dziś i jutro · terminarz lig' for exp in view.expander)
    view.button(key='match_calendar_load').click().run()
    assert not view.exception and view.session_state['calls'] == 1
    assert any('&lt;Home&gt; – Away' in item.value for item in view.markdown)
    assert any('Brak meczów w dostępnych ligach.' == c.value for c in view.caption)
    view.run()
    assert not view.exception and view.session_state['calls'] == 1
