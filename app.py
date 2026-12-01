"""Football Analytics — samodzielna aplikacja Streamlit do analizy sportowej."""
import os
import re
import unicodedata
from datetime import date
from io import StringIO

import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.stats import poisson


LIGI = {
    'Premier League': ('E0', 2021, 30),
    'La Liga': ('SP1', 2014, 28),
    'Bundesliga': ('D1', 2002, 28),
    'Serie A': ('I1', 2019, 28),
    'Ligue 1': ('F1', 2015, 21),
}
COLS = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HST', 'AST', 'HC', 'AC', 'HY', 'AY', 'HR', 'AR']


def season_year(today=None):
    today = today or date.today()
    return today.year - (today.month < 7)


def season_code(year):
    return f'{year % 100:02d}{(year + 1) % 100:02d}'


def season_label(year):
    return f'{year}/{(year + 1) % 100:02d}'


def norm(name):
    name = unicodedata.normalize('NFKD', str(name).casefold())
    return re.sub(r'[^a-z0-9]', '', ''.join(c for c in name if not unicodedata.combining(c)))


def club_key(name):
    return norm(re.sub(r'\b(?:FC|CF|AFC|SC|AC|AS|RC|CD|RCD|UD|SV|SS|US|VfB|VfL)\b', '', str(name), flags=re.I))


# Aliasy historyczne i typowe rozbieżności obu dostawców. Lista klubów
# bieżącego sezonu jest pobierana dynamicznie, nie z tej mapy.
ALIASES = {
    'Man City': ['Manchester City'], 'Man United': ['Manchester United', 'Man Utd'],
    'Brighton': ['Brighton & Hove Albion', 'Brighton Hove'],
    "Nott'm Forest": ['Nottingham Forest', 'Nottm Forest', 'Nottingham'],
    'Tottenham': ['Tottenham Hotspur', 'Spurs'], 'Wolves': ['Wolverhampton Wanderers', 'Wolverhampton'],
    'West Ham': ['West Ham United', 'West Ham Utd'], 'Newcastle': ['Newcastle United', 'Newcastle Utd'],
    'Leeds': ['Leeds United', 'Leeds Utd'], 'Coventry': ['Coventry City'],
    'Ipswich': ['Ipswich Town'], 'Leicester': ['Leicester City'], 'Norwich': ['Norwich City'],
    'Luton': ['Luton Town'], 'Sheffield Utd': ['Sheffield United'], 'Sheffield Weds': ['Sheffield Wednesday'],
    'West Brom': ['West Bromwich Albion'], 'Hull': ['Hull City'], 'Stoke': ['Stoke City'],
    'Birmingham': ['Birmingham City'], 'Bristol City': ['Bristol City FC'],
    'Ath Madrid': ['Atlético de Madrid', 'Atletico Madrid', 'Club Atlético de Madrid', 'Atleti'],
    'Ath Bilbao': ['Athletic Club', 'Athletic Bilbao', 'Athletic'], 'Sociedad': ['Real Sociedad de Fútbol', 'Real Sociedad'],
    'Betis': ['Real Betis Balompié', 'Real Betis'], 'Celta': ['Celta de Vigo', 'Celta Vigo'],
    'Espanol': ['Espanyol', 'Espanyol de Barcelona'], 'Alaves': ['Deportivo Alavés', 'Alavés'],
    'Vallecano': ['Rayo Vallecano', 'Rayo Vallecano de Madrid'], 'Mallorca': ['RCD Mallorca'],
    'Valladolid': ['Real Valladolid'], 'Oviedo': ['Real Oviedo'], 'La Coruna': ['Deportivo La Coruña', 'Deportivo'],
    'Santander': ['Racing Santander', 'Real Racing Club de Santander', 'Racing de Santander'],
    'Gijon': ['Sporting Gijón', 'Real Sporting de Gijón'], 'Zaragoza': ['Real Zaragoza'],
    'Bayern Munich': ['Bayern München', 'Bayern'], 'Dortmund': ['Borussia Dortmund'],
    'RB Leipzig': ['Leipzig'], 'Leverkusen': ['Bayer 04 Leverkusen', 'Bayer Leverkusen'],
    'Ein Frankfurt': ['Eintracht Frankfurt', 'Frankfurt'], "M'gladbach": ['Borussia Mönchengladbach', 'Borussia M’gladbach'],
    'Union Berlin': ['1. FC Union Berlin'], 'FC Koln': ['1. FC Köln', 'Köln'],
    'Mainz': ['1. FSV Mainz 05', 'Mainz 05'], 'Hoffenheim': ['TSG 1899 Hoffenheim', 'TSG Hoffenheim'],
    'Werder Bremen': ['Bremen'], 'Heidenheim': ['1. FC Heidenheim 1846', '1. FC Heidenheim'],
    'Hamburg': ['Hamburger SV', 'HSV'], 'Kiel': ['Holstein Kiel'], 'Paderborn': ['SC Paderborn 07'],
    'Darmstadt': ['SV Darmstadt 98'], 'Hertha': ['Hertha BSC', 'Hertha Berlin'],
    'Schalke 04': ['FC Schalke 04', 'Schalke'], 'Hannover': ['Hannover 96'],
    'Nurnberg': ['1. FC Nürnberg', 'Nürnberg'], 'Fortuna Dusseldorf': ['Fortuna Düsseldorf'],
    'Greuther Furth': ['SpVgg Greuther Fürth'], 'Elversberg': ['SV Elversberg'],
    'Inter': ['Internazionale', 'FC Internazionale Milano', 'Inter Milan'], 'Napoli': ['SSC Napoli'],
    'Atalanta': ['Atalanta BC'], 'Fiorentina': ['ACF Fiorentina'], 'Udinese': ['Udinese Calcio'],
    'Bologna': ['Bologna FC 1909'], 'Genoa': ['Genoa CFC'], 'Cagliari': ['Cagliari Calcio'],
    'Parma': ['Parma Calcio 1913'], 'Como': ['Como 1907'], 'Verona': ['Hellas Verona'],
    'Sassuolo': ['US Sassuolo Calcio'], 'Salernitana': ['US Salernitana 1919'], 'Frosinone': ['Frosinone Calcio'],
    'Pisa': ['Pisa SC', 'AC Pisa'], 'Palermo': ['Palermo FC'], 'Catanzaro': ['US Catanzaro 1929'],
    'Bari': ['SSC Bari'], 'Spezia': ['Spezia Calcio'],
    'Paris SG': ['Paris Saint-Germain', 'PSG'], 'Marseille': ['Olympique de Marseille'],
    'Lyon': ['Olympique Lyonnais', 'Olympique Lyon'], 'Lille': ['LOSC Lille', 'Lille OSC'],
    'Rennes': ['Stade Rennais'], 'Strasbourg': ['RC Strasbourg Alsace'], 'Montpellier': ['Montpellier HSC'],
    'Reims': ['Stade de Reims'], 'Brest': ['Stade Brestois 29', 'Stade Brestois'], 'Clermont': ['Clermont Foot 63', 'Clermont Foot'],
    'St Etienne': ['Saint-Étienne'], 'Angers': ['Angers SCO'], 'Paris FC': ['Paris Football Club'],
    'Le Havre': ['Havre AC'], 'Troyes': ['ESTAC Troyes'], 'Red Star': ['Red Star FC'],
    'Dunkerque': ['USL Dunkerque'], 'Le Mans': ['Le Mans FC'],
}


def match_name(names, roster):
    """Tylko jednoznaczne dopasowanie; bez ryzykownego fuzzy matchingu."""
    for key in (norm, club_key):
        hits = {t for t in roster if any(key(t) == key(n) for n in names if n)}
        if len(hits) == 1:
            return hits.pop()
    for canonical, aliases in ALIASES.items():
        keys = {club_key(x) for x in [canonical, *aliases]}
        if any(club_key(n) in keys for n in names if n):
            hits = {t for t in roster if club_key(t) in keys}
            if len(hits) == 1:
                return hits.pop()
    return None


def clean_results(df, year):
    df = df.reindex(columns=COLS).copy()
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
    for c in COLS[3:]:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=COLS[:5])
    df = df[df.Date.between(pd.Timestamp(year, 7, 1), pd.Timestamp(year + 1, 7, 1), inclusive='left')]
    return df.drop_duplicates(['HomeTeam', 'AwayTeam', 'Date']).sort_values('Date').reset_index(drop=True)


@st.cache_data(ttl=900, show_spinner=False)
def load_results(code, year):
    url = f'https://www.football-data.co.uk/mmz4281/{season_code(year)}/{code}.csv'
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        return clean_results(pd.read_csv(StringIO(response.content.decode('utf-8-sig', errors='replace'))), year), ''
    except (requests.RequestException, ValueError, UnicodeError) as exc:
        return pd.DataFrame(columns=COLS), str(exc)


@st.cache_data(ttl=900, show_spinner=False)
def load_fixtures(competition, year, api_key):
    if not api_key:
        return [], 'Brak klucza API — dostępne są wyniki z CSV.'
    try:
        response = requests.get(f'https://api.football-data.org/v4/competitions/{competition}/matches',
                                params={'season': year}, headers={'X-Auth-Token': api_key}, timeout=15)
        response.raise_for_status()
        matches = response.json().get('matches', [])
        return [m for m in matches if m.get('season', {}).get('startDate', '').startswith(str(year))], ''
    except (requests.RequestException, ValueError) as exc:
        return [], f'Nie udało się pobrać terminarza: {type(exc).__name__}'


def merge_fixtures(current, matches, overrides=None):
    overrides = overrides or {}
    roster = set(current.HomeTeam) | set(current.AwayTeam)
    names, missing, rows, results = {}, set(), [], []
    for m in matches:
        for field in ('homeTeam', 'awayTeam'):
            team = m[field]
            tid = team_id(team)
            if tid in names:
                continue
            variants = [team.get('name'), team.get('shortName'), team.get('tla')]
            mapped = overrides.get(tid) or match_name(variants[:2], roster)
            if not mapped:
                label = variants[0] or variants[1] or str(tid)
                if roster:
                    missing.add((tid, label))
                mapped = label
            names[tid] = mapped
    for m in matches:
        h, a = (names[team_id(m[field])] for field in ('homeTeam', 'awayTeam'))
        d = pd.to_datetime(m['utcDate'], utc=True).tz_convert(None)
        score = m.get('score', {}).get('fullTime', {})
        hg, ag = score.get('home'), score.get('away')
        rows.append({'Kolejka': m.get('matchday'), 'Data': d, 'Gospodarz': h, 'Gość': a,
                     'Status': m.get('status'), 'Wynik': f'{hg}:{ag}' if hg is not None and ag is not None else '—'})
        if m.get('status') == 'FINISHED' and hg is not None and ag is not None and not any(team_id(m[field]) in {tid for tid, _ in missing} for field in ('homeTeam', 'awayTeam')):
            results.append({'Date': d.normalize(), 'HomeTeam': h, 'AwayTeam': a, 'FTHG': hg, 'FTAG': ag})
    # CSV zawiera pełniejsze statystyki. API uzupełnia tylko brakujące wyniki.
    extra = pd.DataFrame(results).reindex(columns=COLS)
    known = set(zip(current.HomeTeam, current.AwayTeam))
    extra = extra[[pair not in known for pair in zip(extra.HomeTeam, extra.AwayTeam)]] if not extra.empty else extra
    current = pd.concat([current, extra], ignore_index=True).sort_values('Date')
    return current, pd.DataFrame(rows), sorted(roster | set(names.values())), sorted(missing, key=lambda x: x[1])


def team_id(team):
    return team.get('id') or team.get('name') or team.get('shortName')


def team_matches(df, team):
    return df[(df.HomeTeam == team) | (df.AwayTeam == team)].sort_values('Date', ascending=False)


def form(df, team, n=5):
    out = []
    for m in team_matches(df, team).head(n).iloc[::-1].itertuples():
        gf, ga = (m.FTHG, m.FTAG) if m.HomeTeam == team else (m.FTAG, m.FTHG)
        out.append('W' if gf > ga else 'L' if gf < ga else 'D')
    return ''.join(out)


def table(df, roster):
    rows = []
    for team in roster:
        games = team_matches(df, team)
        h = games.HomeTeam == team
        gf, ga = np.where(h, games.FTHG, games.FTAG), np.where(h, games.FTAG, games.FTHG)
        w, d, l = int(sum(gf > ga)), int(sum(gf == ga)), int(sum(gf < ga))
        rows.append([team, len(games), w, d, l, int(sum(gf)), int(sum(ga)), int(sum(gf-ga)), 3*w+d, form(df, team)])
    return pd.DataFrame(rows, columns=['Drużyna', 'M', 'W', 'R', 'P', 'GZ', 'GS', 'RG', 'Pkt', 'Forma']).sort_values(['Pkt', 'RG', 'GZ'], ascending=False).reset_index(drop=True)


def weighted_mean(games, column, tau, fallback=np.nan):
    valid = games.dropna(subset=[column, 'Date'])
    if valid.empty:
        return fallback
    age = (valid.Date.max() - valid.Date).dt.total_seconds() / 86400
    return float(np.average(valid[column], weights=np.maximum(np.exp(-age/tau), .01)))


def team_summary(df, team, tau):
    rows = []
    for venue, col, gf, ga, sot, corners, cards in [('Dom', 'HomeTeam', 'FTHG', 'FTAG', 'HST', 'HC', 'HY'),
                                                    ('Wyjazd', 'AwayTeam', 'FTAG', 'FTHG', 'AST', 'AC', 'AY')]:
        games = df[df[col] == team].sort_values('Date').tail(10)
        rows.append({'Miejsce': venue, 'Mecze': len(games), 'Gole zdobyte': weighted_mean(games, gf, tau),
                     'Gole stracone': weighted_mean(games, ga, tau), 'Strzały celne': weighted_mean(games, sot, tau),
                     'Rzuty rożne': weighted_mean(games, corners, tau), 'Żółte kartki': weighted_mean(games, cards, tau)})
    return pd.DataFrame(rows).round(2)


def goal_distribution(df, team, tau):
    """Opisowy model Poissona: rozkład goli w rozegranych meczach klubu."""
    games = team_matches(df, team).copy()
    if games.empty:
        return pd.DataFrame()
    home = games.HomeTeam == team
    games['Goals'] = np.where(home, games.FTHG, games.FTAG)
    rate = weighted_mean(games, 'Goals', tau)
    n = max(6, int(games.Goals.max()))
    return pd.DataFrame({'Gole': [str(i) for i in range(n)] + [f'{n}+'],
                         'Zaobserwowane': [100 * (games.Goals == i).mean() for i in range(n)] + [100 * (games.Goals >= n).mean()],
                         'Model Poissona': [100 * poisson.pmf(i, rate) for i in range(n)] + [100 * poisson.sf(n-1, rate)]}).set_index('Gole')


def main():
    st.set_page_config(page_title='Football Analytics', page_icon='⚽', layout='wide')
    st.title('⚽ Football Analytics')
    year = season_year()
    league = st.sidebar.selectbox('Liga', list(LIGI))
    code, competition, tau = LIGI[league]
    try:
        default_key = st.secrets.get('FOOTBALL_DATA_API_KEY', '')
    except Exception:
        default_key = ''
    key = st.sidebar.text_input('Klucz football-data.org (opcjonalny)', value=default_key or os.getenv('FOOTBALL_DATA_API_KEY', ''), type='password')
    if st.sidebar.button('Odśwież dane'):
        st.cache_data.clear()
        st.rerun()
    current, error = load_results(code, year)
    matches, notice = load_fixtures(competition, year, key)
    _, _, _, missing = merge_fixtures(current, matches)
    if missing:
        overrides = {}
        with st.sidebar.expander('Mapowanie nazw drużyn'):
            options = ['—'] + sorted(set(current.HomeTeam) | set(current.AwayTeam))
            for tid, label in missing:
                selection = st.selectbox(label, options, key=f'mapping_{code}_{year}_{tid}')
                if selection != '—':
                    overrides[tid] = selection
    else:
        overrides = {}
    current, schedule, roster, missing = merge_fixtures(current, matches, overrides)
    st.caption(f'{league} · sezon {season_label(year)} · {len(current)} zakończonych meczów')
    if error:
        st.warning('Nie udało się pobrać bieżącego CSV. Nie zastępuję go wynikami starego sezonu.')
    if notice:
        st.info(notice)
    if missing:
        st.warning('Nazwy wymagające sprawdzenia: ' + ', '.join(label for _, label in missing) + '. Ustaw dopasowanie w panelu bocznym.')
    if not roster or current.empty:
        st.warning('Brak wyników bieżącego sezonu. Spróbuj odświeżyć dane później.')
        return
    st.caption(f'Ostatni wynik w bazie: {current.Date.max():%d.%m.%Y}')
    overview, teams, h2h = st.tabs(['Tabela i terminarz', 'Statystyki drużyn', 'H2H'])
    with overview:
        st.dataframe(table(current, roster), hide_index=True, use_container_width=True)
        if not schedule.empty:
            rounds = sorted(schedule.Kolejka.dropna().unique())
            if rounds:
                future = schedule[schedule.Status.isin(['SCHEDULED', 'TIMED'])].sort_values('Data')
                default = future.iloc[0].Kolejka if not future.empty else rounds[-1]
                selected = st.selectbox('Kolejka', rounds, index=rounds.index(default) if default in rounds else 0)
                st.dataframe(schedule[schedule.Kolejka == selected].sort_values('Data'), hide_index=True, use_container_width=True)
    with teams:
        team = st.selectbox('Drużyna', roster)
        st.write('Forma (od najstarszego):', form(current, team) or 'Brak danych')
        st.caption('Średnie ważone z maksymalnie 10 meczów domowych / wyjazdowych, tylko bieżący sezon.')
        st.dataframe(team_summary(current, team, tau), hide_index=True, use_container_width=True)
        st.subheader('Ostatnie mecze — bieżący sezon')
        st.dataframe(team_matches(current, team).head(10)[COLS[:9]], hide_index=True, use_container_width=True)
        distribution = goal_distribution(current, team, tau)
        if not distribution.empty:
            st.subheader('Rozkład goli w rozegranych meczach')
            st.caption('Porównanie częstości historycznych (%) z opisowym modelem Poissona. Nie jest to prognoza konkretnego meczu.')
            st.bar_chart(distribution)
    with h2h:
        left, right = st.columns(2)
        a = left.selectbox('Pierwszy klub', roster, key='h2h_a')
        others = [t for t in roster if t != a]
        if others:
            b = right.selectbox('Drugi klub', others, key='h2h_b')
            count = st.selectbox('Liczba sezonów', [1, 2, 3, 4], index=0)
            history = [current]
            unavailable = []
            for old_year in range(year-1, year-count, -1):
                old, err = load_results(code, old_year)
                if err:
                    unavailable.append(season_label(old_year))
                history.append(old)
            if unavailable:
                st.warning('Brak danych dla: ' + ', '.join(unavailable))
            all_games = pd.concat(history, ignore_index=True)
            meetings = all_games[((all_games.HomeTeam == a) & (all_games.AwayTeam == b)) | ((all_games.HomeTeam == b) & (all_games.AwayTeam == a))]
            st.dataframe(meetings.sort_values('Date', ascending=False)[COLS[:9]], hide_index=True, use_container_width=True)


if __name__ == '__main__':
    main()
 