"""Football Analytics — samodzielna aplikacja Streamlit do analizy sportowej."""
import sqlite3
from forecast_store import ForecastDatabaseError, observation, postgres_observation
import os
import re
import unicodedata
from datetime import date, timedelta
from hashlib import blake2b
from html import escape
from io import StringIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy.stats import fisher_exact, hypergeom, nbinom, poisson, rv_discrete

LIGI = {
    'Premier League': ('E0', 2021, 30),
    'La Liga': ('SP1', 2014, 28),
    'Bundesliga': ('D1', 2002, 28),
    'Serie A': ('I1', 2019, 28),
    'Ligue 1': ('F1', 2015, 21),
    'Championship': ('E1', 'ELC', 30),
    'Eredivisie': ('N1', 'DED', 28),
    'Primeira Liga': ('P1', 'PPL', 28),
}
COLS = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HST', 'AST', 'HC', 'AC', 'HY', 'AY', 'HR', 'AR', 'HS', 'AS', 'HF', 'AF']
LEAGUE_ICONS = {'E0': 'PL', 'SP1': 'PD', 'D1': 'BL1', 'I1': 'SA', 'F1': 'FL1',
                'E1': 'ELC', 'N1': 'DED', 'P1': 'PPL'}

CSS = """
<style>
.trend-summary {border:1px solid var(--card-border);border-radius:10px;padding:10px 12px;
 background:var(--card-bg);margin-bottom:10px;font-size:.88rem;}
.trend-summary strong {color:var(--ui-green);font-variant-numeric:tabular-nums;}
.stMarkdown .trend-list {display:grid;gap:8px;margin:6px 0 10px;padding:0;list-style:none;}
.trend-row {padding:8px 10px;border:1px solid var(--card-border);border-radius:8px;background:var(--card-bg);}
.trend-line {display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:.85rem;}
.trend-team {display:flex;align-items:center;gap:6px;min-width:0;overflow-wrap:anywhere;}
.trend-team img {width:23px;height:23px;object-fit:contain;flex-shrink:0;}
.trend-value {font-weight:750;white-space:nowrap;font-variant-numeric:tabular-nums;}
.trend-value small {font-size:.73rem;font-weight:450;color:var(--card-muted);}
.trend-track {position:relative;margin:6px 0 1px;height:6px;background:var(--card-border);border-radius:4px;}
.trend-fill {display:block;height:100%;border-radius:4px;background:var(--ui-green);}
.trend-reference {position:absolute;top:-2px;height:10px;width:2px;background:var(--card-text);}
.round-review td:first-child { white-space:normal; overflow-wrap:anywhere; }
.round-review :is(th,td):last-child { width:1%; white-space:nowrap; text-align:right; font-variant-numeric:tabular-nums; }
.round-review-pair { display:flex; flex-direction:column; gap:3px; }
.round-review-team { display:grid; grid-template-columns:16px minmax(0,1fr); align-items:center; gap:6px; }
.round-review-team img { width:16px; height:16px; object-fit:contain; }
:root {
 --card-bg: color-mix(in srgb, currentColor 5%, transparent);
 --card-border: color-mix(in srgb, currentColor 20%, transparent);
 --card-text: currentColor;
 --card-muted: color-mix(in srgb, currentColor 78%, transparent);
 --card-accent: color-mix(in srgb, #28866b 45%, currentColor);
}
h1,h2,h3 { letter-spacing: -.025em; }
.hero { border:1px solid var(--card-border);border-left:4px solid #4caf50;border-radius:12px;padding:18px 22px;background:var(--card-bg);color:var(--card-text);display:flex;align-items:center;gap:14px; }
.hero img { width:48px;height:48px;object-fit:contain; }
.hero img.premier-league-logo { background-color:light-dark(transparent,#ece9ef); }
.hero strong { font-size:1.55rem; }
.hero small { display:block;color:var(--card-muted); }
.match-card { background:var(--card-bg);color:var(--card-text);border:1px solid var(--card-border);border-radius:10px;padding:12px; }
.match-line { display:grid;grid-template-columns:1fr auto 1fr;gap:8px;align-items:center; }
.club { display:flex;align-items:center;gap:7px;min-width:0;font-size:.92em;font-weight:700; }
.club:last-child { justify-content:flex-end;text-align:right; }
.club img { width:30px;height:30px;object-fit:contain;flex-shrink:0; }
.score { text-align:center;font-size:1.2em;font-weight:800;white-space:nowrap; }
.score small { display:block;color:var(--card-muted);font-size:.46em;font-weight:600; }
.card-chances-label { display:block; margin-top:12px; font-size:.68rem; font-weight:750;
 letter-spacing:.075em; text-transform:uppercase; }
.card-chances-label + .card-odds { margin-top:5px; }
.exact-score { display:grid; grid-template-columns:minmax(0,1fr) auto; gap:4px 10px;
 align-items:center; padding:7px 10px; margin-top:8px; border:1px solid var(--card-border);
 border-radius:8px; color:var(--card-text); font-size:.76rem; }
.exact-score small { color:var(--card-muted); font-size:inherit; }
.exact-score-value { display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 8px; }
.exact-score-value b { font-size:1.04rem; font-variant-numeric:tabular-nums; }
.calendar-list { display:grid; gap:4px; }
.calendar-match { border-bottom:1px solid var(--card-border); padding:5px 2px; font-size:.86rem;
 overflow-wrap:anywhere; }
.calendar-match small { display:block; font-size:.73rem; color:var(--card-muted); }
@media (max-width:560px) {
 .exact-score { border:0; padding:2px 0; margin-top:5px; font-size:.72rem; color:var(--card-muted); gap:2px 6px; }
 .exact-score-value { gap:3px 6px; }
 .exact-score-value b { font-size:.8rem; color:var(--card-text); }
}
.match-meta { text-align:center;color:var(--card-muted);font-size:.72em;margin-top:8px; }
.form-row { display:flex;justify-content:space-between;margin-top:9px;gap:8px; }
.form-badge { display:inline-block;text-align:center;border-radius:5px;padding:2px 6px;font-weight:700;font-size:.72em;margin:1px;color:#fff; }
.section-header { border-left:3px solid #4caf50;padding-left:9px;font-weight:700;margin:14px 0 8px; }
.date-bar { background:var(--card-bg);border-radius:6px;padding:5px 10px;color:var(--card-muted);font-weight:600;font-size:.82em;margin:12px 0 4px; }
.hero { background:var(--card-bg);padding:24px; }
.match-card { padding:18px;border:1px solid var(--card-border); }
.club img { width:42px;height:42px; }
.score { font-size:1.55em; }
.compare { background:var(--card-bg);border:1px solid var(--card-border);border-radius:12px;padding:12px 16px;margin:6px 0; }
.compare-line { display:grid;grid-template-columns:52px 1fr 52px;align-items:center;text-align:center;gap:12px;font-size:.86em;color:var(--card-text); }
.compare-name { color:var(--card-muted);font-size:.77em;font-weight:600; }
.compare-bar { height:6px;background:#8192a22a;border-radius:20px;display:flex;overflow:hidden;margin:5px 0 12px;gap:4px; }
.stats-grid { display:grid;grid-template-columns:repeat(auto-fit,minmax(115px,1fr));gap:10px;margin:8px 0 16px; }
.stats-tile { padding:12px;background:var(--card-bg);border:1px solid var(--card-border);border-radius:12px;color:var(--card-text); }
.stats-tile small { display:block;color:var(--card-muted);font-size:.73em; }
.stats-tile strong { font-size:1.45em; }
.forecast-tile { min-width:0; }
.forecast-grid .forecast-tile strong.over-line { font-size:clamp(.875rem, 3.8vw, 1.15rem);white-space:nowrap; }
.outcome-grid { display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:8px 0; }
.outcome { border:1px solid var(--card-border);border-radius:8px;padding:8px 10px;color:var(--card-text); }
.outcome small { display:block;color:var(--card-muted);font-size:.77rem;line-height:1.2; }
.outcome strong { display:block;font-size:1.12rem; }
.stats-tile .forecast-split { display:flex; flex-wrap:wrap; gap:4px 12px; }
@media (max-width:560px) {
 .match-card { padding:12px; }
 .match-line .club { flex-wrap:wrap; overflow-wrap:anywhere; }
 .match-line .club img { width:27px;height:27px; }
}
.forecast-grid { grid-template-columns:repeat(auto-fit,minmax(min(100%,125px),1fr));gap:6px;margin:6px 0 10px; }
@media(max-width:560px) { .forecast-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
.card-btts { display:flex; flex-wrap:wrap; gap:3px 6px; align-items:baseline; margin:5px 0 0;
             color:var(--card-muted); font-size:.78rem; }
.card-btts b { color:var(--card-text); font-variant-numeric:tabular-nums; }
.forecast-grid .stats-tile, .market-grid .outcome, .forecast-outcomes .outcome { padding:8px;border-radius:8px;min-width:0;background:var(--card-bg); }
.forecast-grid .stats-tile strong, .market-grid .outcome strong, .forecast-outcomes .outcome strong { font-size:1.15rem;line-height:1.3;display:block;font-variant-numeric:tabular-nums; }
.forecast-grid .forecast-btts strong { font-size:1rem; }
.forecast-grid .stats-tile small, .market-grid .outcome small, .forecast-outcomes .outcome small { font-size:.75rem;line-height:1.4;overflow-wrap:anywhere; }
.market-grid, .forecast-outcomes { gap:6px;margin:6px 0; }
.market-grid .market-pair { display:flex;justify-content:space-between;gap:3px;flex-wrap:wrap; }
.match-detail-meta { font-size:.74rem;line-height:1.45;color:var(--card-muted);margin:4px 0 8px; }
.match-detail-meta summary { cursor:pointer;font-weight:600; }
.match-detail-meta p { font-size:inherit;margin:5px 0; }
.compact-prob { display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 10px;border:1px solid var(--card-border);border-radius:8px;background:var(--card-bg);font-size:.82rem;margin:4px 0; }
.match-summary { background:var(--card-bg);border:1px solid var(--card-border);border-left:3px solid #36b986;border-radius:8px;padding:10px 12px;margin:4px 0 10px;color:var(--card-text); }
.match-summary p { font-size:.84rem;line-height:1.55;margin:0 0 8px; }
.match-summary-bottom { display:flex;align-items:center;gap:8px;border-top:1px solid var(--card-border);padding-top:7px;font-size:.78rem; }
.match-summary-bottom strong { margin-left:auto;font-size:1.15rem; }
.match-summary-bottom small,.match-summary-note { color:var(--card-muted);font-size:.72rem; }
.match-summary-note { display:block;margin-top:4px; }
.compact-prob strong { font-size:1.15rem;font-variant-numeric:tabular-nums; }
@media(max-width:560px) {
 .forecast-grid .stats-tile, .market-grid .outcome, .forecast-outcomes .outcome { padding:6px; }
 .forecast-grid .stats-tile small, .market-grid .outcome small, .forecast-outcomes .outcome small { font-size:.72rem; }
}
.table-wrap { background:var(--card-bg);border:1px solid var(--card-border);border-radius:13px;overflow-x:auto; }
.league-table { width:100%;border-collapse:collapse;white-space:nowrap;color:var(--card-text);font-size:.83em; }
.league-table th { color:var(--card-muted);font-size:.76em;text-align:center;padding:11px 8px; }
.league-table td { border-top:1px solid var(--card-border);padding:10px 8px;text-align:center; }
.league-table td:nth-child(2),.league-table th:nth-child(2) { text-align:left; }
.league-table td img { width:24px;height:24px;object-fit:contain;vertical-align:middle;margin-right:8px; }
.league-table .points { font-weight:800;color:var(--card-accent); }
.league-table tr:hover { background:#35ae8010; }
.mini-match { display:grid;grid-template-columns:80px 1fr 1fr 50px 28px;gap:8px;align-items:center;padding:8px 4px;border-bottom:1px solid var(--card-border);font-size:.8em;color:var(--card-text); }
.mini-match small { color:var(--card-muted); }
.model-panel { background:var(--card-bg);border:1px solid var(--card-border);border-radius:14px;padding:16px;margin:6px 0 12px;color:var(--card-text); }
.model-panel h4 { margin:0 0 8px;font-size:.95em; }
.model-panel .model-number { font-size:2.1em;font-weight:800;letter-spacing:-.03em;color:var(--card-accent); }
.model-panel .model-label { font-size:.75em;color:var(--card-muted); }
.model-panel .model-row { display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px; }
.model-panel .model-cell { border:1px solid var(--card-border);border-radius:10px;padding:12px;text-align:center; }
.distribution-summary { font-size:.8em;color:var(--card-muted);padding:4px 0; }
[data-testid='stTabs'] button { font-weight:650; }
@media(max-width:600px) { .club img { width:27px;height:27px; } .club {font-size:.8em;} .match-card{padding:10px;} .hero{padding:12px;} .hero strong{font-size:1.05rem;} .mini-match{grid-template-columns:67px 1fr 50px 38px 24px;gap:4px;} }
[data-testid='stMetric'] { border:1px solid var(--card-border);border-radius:10px;padding:12px; }
[data-testid='stExpander'] details { border-color:var(--card-border);border-radius:8px; }
[data-testid='stTabs'] button[aria-selected='true'] { font-weight:750; }
.stApp { background-color:light-dark(#f5f6f5,var(--st-background-color,#0e1117));
 color:light-dark(#2e3432,var(--st-text-color,#fafafa));
 --card-bg:light-dark(white,color-mix(in srgb,currentColor 5%,transparent));
 --card-border:light-dark(#dce1de,color-mix(in srgb,currentColor 20%,transparent));
 --ui-green:light-dark(#17634c,#84c6af); }
.form-badge { filter:saturate(.65); }
.stApp [role="tab"][aria-selected="true"], .stApp details[open] > summary { color:var(--ui-green); }
.stApp [data-baseweb="tab-highlight"] { background:var(--ui-green); }
.card-odds { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:5px;
 align-items:center; font-size:.76rem; margin-top:9px; color:var(--card-muted); }
.card-odds > span { display:grid; justify-items:center; gap:2px; padding:5px 2px;
 background:light-dark(#e9efed,#283230); border:1px solid light-dark(#b6c7c2,#52625d);
 border-radius:6px; color:light-dark(#293431,#edf3f0); line-height:1.25; }
.card-odds small { font-size:.75rem; }
.card-odds strong { font-size:1.15rem; font-weight:600; font-variant-numeric:tabular-nums; }
.card-chances-label + .card-odds > span { background:light-dark(#f3f6f5,#202b2b);
 border-color:light-dark(#ccd8d4,#4d615d); border-radius:8px; }
.card-chances-label + .card-odds > .leading-outcome { background:light-dark(#e2f2eb,#25463c);
 border-color:light-dark(#548873,#77b59d); }
.card-chances-label + .card-odds strong { font-size:1.27rem; font-weight:700; }
.card-chances-label + .card-odds > .leading-outcome strong { font-weight:800; }
.market-grid .outcome small, .match-card > small {color:light-dark(#424b47,#d6ded9);}
.context-signals { display:grid; gap:7px; margin:4px 0 7px; }
.context-signal { background:var(--card-bg); color:var(--card-text);
 border:1px solid var(--card-border); border-left:3px solid var(--ui-green);
 border-radius:8px; padding:9px 10px; min-width:0; }
.context-signal-title { display:block; font-size:.86rem; overflow-wrap:anywhere; }
.context-signal-scope { display:block; font-size:.73rem; color:var(--card-muted); }
.context-signal-values { display:flex; flex-wrap:wrap; gap:3px 14px; margin-top:5px;
 font-size:.76rem; font-variant-numeric:tabular-nums; }
.context-signal-values strong { font-size:.85rem; }
.context-signal-values small { color:var(--card-muted); font-size:inherit; }
.context-lines { padding-left:1.1rem; margin:.25rem 0 .75rem; }
.context-lines li { font-size:.84rem; line-height:1.55; }
@media (max-width:640px) {
 .stApp [role="tablist"] { flex-wrap:wrap; height:auto; gap:2px 8px; }
 .stApp [role="tablist"] button { min-height:44px; padding:0 5px; }
 .stApp [data-baseweb="tab-highlight"], .stApp [data-baseweb="tab-border"] { display:none; }
 .stApp [role="tab"][aria-selected="true"] { box-shadow:inset 0 -2px var(--ui-green); }
 .mini-match { grid-template-columns:64px minmax(0,1fr) 44px 30px 22px; }
 .mini-match b, .compare-name { overflow-wrap:anywhere; }
}
.mobile-table { width:100%; border-collapse:collapse; font-size:.875rem; }
.mobile-table td,.mobile-table th { padding:7px 4px; border-bottom:1px solid var(--card-border); text-align:left; overflow-wrap:anywhere; }
.mobile-table th { font-weight:650; }
.standing-club { display:flex; align-items:center; gap:5px; }
.standing-club img { flex:none; width:18px; height:18px; object-fit:contain; }
.history-bars { padding:8px 0; font-size:.875rem; font-variant-numeric:tabular-nums; }
.history-labels { display:flex; justify-content:space-between; gap:8px; margin-bottom:6px; }
.history-bar { display:grid; grid-template-columns:3ch minmax(0,1fr) 7ch; gap:8px; align-items:center; }
.history-bar > :last-child { text-align:right; }
.history-track i { display:block; height:9px; background:var(--ui-green); }
.compare-clubs { display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;
                 color:var(--card-text);font-size:.875rem;overflow-wrap:anywhere; }
.compare-clubs > :last-child { text-align:right; }
.match-history-shares { width:100%; table-layout:fixed; border-collapse:collapse; font-size:.875rem; }
.match-history-shares th,.match-history-shares td { border:0; border-bottom:1px solid var(--card-border);
                    padding:6px 4px; text-align:left; overflow-wrap:anywhere; }
.match-history-shares th:first-child { width:3.75rem; }
.match-history-shares small { display:block; font-size:.73rem; font-weight:400; color:var(--card-muted); }
.match-history-shares td { font-variant-numeric:tabular-nums; }
.match-history-shares .history-track { display:block; height:4px; margin-top:3px; border-radius:4px;
                   background:#8192a22a; overflow:hidden; }
.match-history-shares .history-track i { height:4px; background:#38b88a; }
.match-history-shares td:last-child .history-track i { background:#5791e8; }
</style>
"""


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
    'Sunderland': ['Sunderland AFC'], 'Swansea': ['Swansea City'], 'Cardiff': ['Cardiff City'],
    'Almeria': ['UD Almería'], 'Las Palmas': ['UD Las Palmas'],
    'Burgos': ['Burgos CF'], 'Mirandes': ['CD Mirandés'], 'Albacete': ['Albacete Balompié'],
    'Karlsruhe': ['Karlsruher SC'], 'Magdeburg': ['1. FC Magdeburg'], 'Kaiserslautern': ['1. FC Kaiserslautern'],
    'Braunschweig': ['Eintracht Braunschweig'], 'Preussen Munster': ['SC Preußen Münster'],
    'Monza': ['AC Monza'], 'Cremonese': ['US Cremonese'], 'Modena': ['Modena FC 2018'],
    'Sampdoria': ['UC Sampdoria'], 'Sudtirol': ['FC Südtirol'], 'Virtus Entella': ['Virtus Entella'],
    'Blackburn': ['Blackburn Rovers'], 'Bolton': ['Bolton Wanderers'],
    'Charlton': ['Charlton Athletic'], 'Derby': ['Derby County'], 'Lincoln': ['Lincoln City'],
    'Preston': ['Preston North End'], 'QPR': ['Queens Park Rangers'],
    'Ajax': ['AFC Ajax Amsterdam', 'Ajax Amsterdam'], 'AZ Alkmaar': ['AZ'],
    'Den Haag': ['ADO Den Haag'], 'Excelsior': ['SBV Excelsior', 'Excelsior Rotterdam'],
    'Feyenoord': ['Feyenoord Rotterdam'], 'For Sittard': ['Fortuna Sittard'],
    'Nijmegen': ['NEC', 'NEC Nijmegen'], 'PSV Eindhoven': ['PSV'],
    'Twente': ['FC Twente 65', 'FC Twente Enschede'], 'Zwolle': ['PEC Zwolle'],
    'Academico Viseu': ['Académico de Viseu FC', 'Académico de Viseu'],
    'Benfica': ['SL Benfica', 'Sport Lisboa e Benfica'], 'Casa Pia': ['Casa Pia AC'],
    'Estoril': ['GD Estoril Praia', 'Estoril Praia'],
    'Estrela': ['CF Estrela da Amadora', 'Estrela Amadora', 'Estrela da Amadora'],
    'Guimaraes': ['Vitória SC', 'Vitória de Guimarães', 'Vitória Guimarães'],
    'Maritimo': ['CS Marítimo'], 'Santa Clara': ['CD Santa Clara', 'Santa Clara Açores'],
    'Sp Braga': ['Sporting Clube de Braga', 'SC Braga', 'Braga'],
    'Sp Lisbon': ['Sporting Clube de Portugal', 'Sporting CP', 'Sporting Lisbon'],
    'Lorient': ['FC Lorient'], 'Metz': ['FC Metz'], 'Grenoble': ['Grenoble Foot 38'],
}


def match_name(names, roster):
    """Tylko jednoznaczne dopasowanie; bez ryzykownego fuzzy matchingu."""
    for key in (norm, club_key):
        hits = {t for t in roster if any(key(t) == key(n) for n in names if n)}
        if hits:
            return hits.pop() if len(hits) == 1 else None
    hits = set()
    for canonical, aliases in ALIASES.items():
        keys = {club_key(x) for x in [canonical, *aliases]}
        if any(club_key(n) in keys for n in names if n):
            hits.update(t for t in roster if club_key(t) in keys)
    return hits.pop() if len(hits) == 1 else None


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
        filtered = [m for m in matches if str(m.get('season', {}).get('startDate', '')).startswith(str(year))
                    and f'{year}-07-01' <= (m.get('utcDate') or '')[:10] < f'{year+1}-07-01']
        return filtered, '' if filtered else 'API nie zwróciło terminarza bieżącego sezonu.'
    except (requests.RequestException, ValueError) as exc:
        return [], f'Nie udało się pobrać terminarza: {type(exc).__name__}'


MATCH_DAY_STATUSES = {
    'SCHEDULED': 'Zaplanowany', 'TIMED': 'Zaplanowany', 'IN_PLAY': 'W trakcie', 'PAUSED': 'Przerwa',
    'FINISHED': 'Zakończony', 'POSTPONED': 'Przełożony', 'SUSPENDED': 'Wstrzymany',
    'CANCELLED': 'Odwołany', 'AWARDED': 'Walkower',
}


def calendar_rows(matches, day):
    league_names = {LEAGUE_ICONS[code]: name for name, (code, _, _) in LIGI.items()}
    last = day + timedelta(days=1)
    rows, seen = [], set()
    for match in matches:
        if not isinstance(match, dict):
            continue
        fixture = match.get('id')
        competition, home_team, away_team = (match.get(k) for k in ('competition', 'homeTeam', 'awayTeam'))
        if not all(isinstance(item, dict) for item in (competition, home_team, away_team)):
            continue
        league = league_names.get(competition.get('code'))
        home, away = home_team.get('shortName') or home_team.get('name'), away_team.get('shortName') or away_team.get('name')
        if type(fixture) is not int or fixture in seen or not league or not all(isinstance(team, str) and team.strip() for team in (home, away)):
            continue
        kickoff = pd.to_datetime(match.get('utcDate'), utc=True, errors='coerce')
        if pd.isna(kickoff):
            continue
        local = kickoff.tz_convert('Europe/Warsaw')
        if not day <= local.date() <= last:
            continue
        status = match.get('status')
        if status not in MATCH_DAY_STATUSES:
            continue
        seen.add(fixture)
        approximate = status in ('SCHEDULED', 'POSTPONED', 'CANCELLED', 'SUSPENDED')
        label = 'Godzina do potwierdzenia' if status == 'SCHEDULED' else ('—' if approximate else local.strftime('%H:%M'))
        rows.append((local.date(), local, league, home, away, label, MATCH_DAY_STATUSES[status]))
    return sorted(rows, key=lambda row: (row[0], row[1], row[2], row[3]))


@st.cache_data(ttl=900, show_spinner=False)
def load_match_calendar(day, api_key):
    """Single cached Football-Data.org call, exclusively after explicit request."""
    if not api_key:
        return [], 'Terminarz jest niedostępny bez konfiguracji Football-Data.org.'
    try:
        # dateTo is exclusive; pad in UTC then filter for the two Warsaw dates.
        response = requests.get('https://api.football-data.org/v4/matches',
                                params={'dateFrom': (day - timedelta(days=1)).isoformat(),
                                        'dateTo': (day + timedelta(days=2)).isoformat(),
                                        'competitions': ','.join(LEAGUE_ICONS.values())},
                                headers={'X-Auth-Token': api_key}, timeout=15)
        response.raise_for_status()
        payload = response.json()
        matches = payload.get('matches') if isinstance(payload, dict) else None
        if not isinstance(matches, list):
            raise ValueError('invalid matches shape')
        return calendar_rows(matches, day), ''
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        return [], 'Nie udało się teraz pobrać terminarza. Wybór pojedynczej ligi nadal działa niezależnie.'


def render_match_calendar(api_key):
    day = pd.Timestamp.now(tz='Europe/Warsaw').date()
    with st.expander('Dziś i jutro · terminarz lig'):
        if not api_key:
            st.caption('Terminarz jest niedostępny bez konfiguracji Football-Data.org.')
            return
        if st.button('Pokaż mecze', key='match_calendar_load'):
            results, error = load_match_calendar(day, api_key)
            st.session_state['match_calendar'] = (day, results, error)
        stored = st.session_state.get('match_calendar')
        if not stored or stored[0] != day:
            st.caption('Mecze z obsługiwanych lig. Godziny w czasie polskim.')
            return
        _, rows, error = stored
        if error:
            st.caption(error)
            return
        for offset, label in enumerate(('Dziś', 'Jutro')):
            current = day + timedelta(days=offset)
            entries = [row for row in rows if row[0] == current]
            st.markdown(f'**{label} · {current:%d.%m}**')
            if not entries:
                st.caption('Brak meczów w dostępnych ligach.')
                continue
            cards = []
            for _, _, league, home, away, kickoff, status in entries:
                time_status = status if kickoff == '—' else f'{kickoff} · {status}'
                cards.append(f'<div class="calendar-match"><b>{escape(home)} – {escape(away)}</b>'
                             f'<small>{escape(league)} · {escape(time_status)}</small></div>')
            st.markdown('<div class="calendar-list">' + ''.join(cards) + '</div>', unsafe_allow_html=True)
        st.caption('Terminarz Football-Data.org · czas polski.')


def names_from_results(current, dated_matches):
    """Potwierdź tożsamość przez zgodne daty, wyniki i role w obu źródłach."""
    by_score = {}
    for row in current.itertuples(index=False):
        key = (row.Date.normalize(), row.FTHG, row.FTAG)
        by_score.setdefault(key, []).append((row.HomeTeam, row.AwayTeam))
    candidates, days = {}, {}
    for match, kickoff in dated_matches:
        if match.get('status') != 'FINISHED':
            continue
        score = match.get('score', {}).get('fullTime', {})
        day = kickoff.normalize()
        pairs = by_score.get((day, score.get('home'), score.get('away')), [])
        if not pairs:
            continue
        for side, field in enumerate(('homeTeam', 'awayTeam')):
            tid = team_id(match[field])
            clubs = {pair[side] for pair in pairs}
            candidates.setdefault(tid, clubs.copy()).intersection_update(clubs)
            days.setdefault(tid, set()).add(day)
    return {tid: next(iter(clubs)) for tid, clubs in candidates.items()
            if len(clubs) == 1 and len(days[tid]) >= 3}


def merge_fixtures(current, matches, overrides=None):
    overrides = overrides or {}
    roster = set(current.HomeTeam) | set(current.AwayTeam)
    names, missing, rows, results = {}, set(), [], []
    dated_matches = {}
    for match in matches:
        kickoff = pd.to_datetime(match.get('utcDate'), utc=True, errors='coerce')
        if pd.notna(kickoff):
            fixture_id = match.get('id')
            key = ('id', fixture_id) if fixture_id is not None else ('row', len(dated_matches))
            dated_matches[key] = (match, kickoff.tz_convert(None))
    confirmed = names_from_results(current, dated_matches.values())
    for m, _ in dated_matches.values():
        for field in ('homeTeam', 'awayTeam'):
            team = m[field]
            tid = team_id(team)
            if tid in names:
                continue
            variants = [team.get('name'), team.get('shortName'), team.get('tla')]
            mapped = overrides.get(tid) or match_name(variants[:2], roster) or confirmed.get(tid)
            if mapped in names.values():
                mapped = None
            if not mapped:
                label = variants[0] or variants[1] or str(tid)
                if roster:
                    missing.add((tid, label))
                mapped = label
            names[tid] = mapped
    unresolved = {tid for tid, _ in missing}
    for m, d in dated_matches.values():
        h, a = (names[team_id(m[field])] for field in ('homeTeam', 'awayTeam'))
        score = m.get('score', {}).get('fullTime', {})
        hg, ag = score.get('home'), score.get('away')
        rows.append({'FixtureID': m.get('id'), 'Kolejka': m.get('matchday'), 'Data': d, 'Gospodarz': h, 'Gość': a,
                     'HomeID': team_id(m['homeTeam']), 'AwayID': team_id(m['awayTeam']),
                     'Unmapped': tuple(names[team_id(m[field])] for field in ('homeTeam', 'awayTeam')
                                       if team_id(m[field]) in unresolved),
                     'Status': m.get('status'), 'Wynik': f'{hg}:{ag}' if hg is not None and ag is not None else '—'})
        if (m.get('status') == 'FINISHED' and hg is not None and ag is not None
                and all(team_id(m[field]) not in unresolved for field in ('homeTeam', 'awayTeam'))):
            results.append({'FixtureID': m.get('id'), 'Date': d.normalize(), 'HomeTeam': h, 'AwayTeam': a, 'FTHG': hg, 'FTAG': ag})
    # CSV zawiera pełniejsze statystyki. API uzupełnia tylko brakujące wyniki.
    if results:
        known = {}
        for game in current.itertuples():
            known.setdefault((game.HomeTeam, game.AwayTeam), set()).add((game.Date, game.FTHG, game.FTAG))
        additions = []
        for pair, group in pd.DataFrame(results).groupby(['HomeTeam', 'AwayTeam'], sort=False):
            csv_games = known.get(pair, set())
            if len(group) == 1 or group.FixtureID.isna().any() or group.Date.duplicated().any():
                if not csv_games:
                    additions.append(group.sort_values('Date', kind='stable').tail(1))
                continue
            # Every CSV row must first be accounted for by an exact finished API record.
            signatures = list(zip(group.Date, group.FTHG, group.FTAG))
            if csv_games.issubset(signatures):
                additions.append(group.loc[[item not in csv_games for item in signatures]])
        if additions:
            extra = pd.concat(additions).reindex(columns=COLS)
            if not extra.empty:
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
    for venue, col, gf, ga, sot, corners, cards, red, shots, fouls in [('Dom', 'HomeTeam', 'FTHG', 'FTAG', 'HST', 'HC', 'HY', 'HR', 'HS', 'HF'),
                                                    ('Wyjazd', 'AwayTeam', 'FTAG', 'FTHG', 'AST', 'AC', 'AY', 'AR', 'AS', 'AF')]:
        games = df[df[col] == team].sort_values('Date').tail(10)
        rows.append({'Miejsce': venue, 'Mecze': len(games), 'Gole zdobyte': weighted_mean(games, gf, tau),
                     'Gole stracone': weighted_mean(games, ga, tau), 'Strzały celne': weighted_mean(games, sot, tau),
                     'Rzuty rożne': weighted_mean(games, corners, tau), 'Żółte kartki': weighted_mean(games, cards, tau),
                     'Czerwone kartki': weighted_mean(games, red, tau), 'Strzały': weighted_mean(games, shots, tau),
                     'Faule': weighted_mean(games, fouls, tau)})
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


def crest(team_id_value):
    if str(team_id_value).isdigit():
        return f'<img src="https://crests.football-data.org/{team_id_value}.png" alt="">'
    return ''


def form_badges(value):
    colors = {'W': '#2e7d32', 'D': '#8c5a14', 'L': '#c62828'}
    return ''.join(f'<span class="form-badge" style="background:{colors[x]}">{x}</span>' for x in value)


def recent_table(df, team, n=5, venue='Ogółem'):
    games = team_matches(df, team)
    if venue == 'Dom':
        games = games[games.HomeTeam == team]
    elif venue == 'Wyjazd':
        games = games[games.AwayTeam == team]
    games = games.head(n)
    home = games.HomeTeam == team
    gf, ga = np.where(home, games.FTHG, games.FTAG), np.where(home, games.FTAG, games.FTHG)
    return pd.DataFrame({'Data': games.Date.dt.strftime('%d.%m.%Y'), 'Rywal': np.where(home, games.AwayTeam, games.HomeTeam),
                         'Miejsce': np.where(home, 'Dom', 'Wyjazd'), 'Wynik': [f'{int(a)}:{int(b)}' for a,b in zip(gf,ga)],
                         'Rezultat': np.where(gf > ga, 'W', np.where(gf < ga, 'L', 'D'))})


def meetings(df, h, a):
    return df[((df.HomeTeam == h) & (df.AwayTeam == a)) | ((df.HomeTeam == a) & (df.AwayTeam == h))].sort_values('Date', ascending=False)


def context(df, team):
    games = team_matches(df, team)
    if games.empty:
        return 'Brak zakończonych spotkań.'
    home = games.HomeTeam == team
    gf, ga = np.where(home, games.FTHG, games.FTAG), np.where(home, games.FTAG, games.FTHG)
    return (f'Mecze: {len(games)} · zwycięstwa: {sum(gf > ga)} · remisy: {sum(gf == ga)} · '
            f'porażki: {sum(gf < ga)} · bramki: {int(sum(gf))}:{int(sum(ga))} · '
            f'czyste konta: {sum(ga == 0)} · ostatni mecz: {games.Date.max():%d.%m.%Y}.')


def crest_index(schedule):
    if schedule.empty:
        return {}
    return {**dict(zip(schedule.Gospodarz, schedule.HomeID)), **dict(zip(schedule.Gość, schedule.AwayID))}


def compact_table(frame):
    st.markdown(frame.to_html(index=False, border=0, classes='mobile-table',
                              na_rep='—', float_format=lambda v: f'{v:g}'), unsafe_allow_html=True)


def compact_standings(standings, clubs=None, ids=None):
    rows = standings.assign(Poz=range(1, len(standings) + 1))
    if clubs is not None:
        rows = rows[rows.Drużyna.isin(clubs)]
    rows = rows[['Poz', 'Drużyna', 'M', 'RG', 'Pkt']].rename(columns={'Poz': 'Poz.'})
    if ids is None:
        compact_table(rows)
        return
    body = []
    for pos, club, played, difference, points in rows.itertuples(index=False, name=None):
        name = f'<span class="standing-club">{crest(ids.get(club))}<span>{escape(club)}</span></span>'
        body.append(f'<tr><td>{pos}</td><td>{name}</td><td>{played}</td><td>{difference}</td><td>{points}</td></tr>')
    headers = ''.join(f'<th scope="col">{col}</th>' for col in rows.columns)
    st.markdown(f'<table class="mobile-table"><thead><tr>{headers}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table>', unsafe_allow_html=True)


def club_statistics(games, club, tau):
    rows = team_summary(games, club, tau).set_index('Miejsce').T.rename_axis('Statystyka')
    compact_table(rows.rename_axis(columns=None).reset_index())


def meeting_results(games):
    if games.empty:
        st.caption('Brak spotkań w dostępnych danych.')
        return
    rows = pd.DataFrame({'Data': games.Date.dt.strftime('%d.%m.%y'),
                         'Gospodarze': games.HomeTeam, 'Goście': games.AwayTeam,
                         'Wynik': games.FTHG.astype('Int64').astype(str) + ':' + games.FTAG.astype('Int64').astype(str)})
    compact_table(rows)


def render_standings(standings, ids):
    headings = ['#','Drużyna','M','W','R','P','GZ','GS','RG','Pkt','Ostatnie 5']
    rows = []
    for pos, entry in enumerate(standings.itertuples(index=False, name=None), 1):
        team, *stats, form_value = entry
        values = ''.join(f'<td class="{"points" if i == len(stats)-1 else ""}">{v}</td>' for i,v in enumerate(stats))
        rows.append(f'<tr><td>{pos}</td><td>{crest(ids.get(team))}<b>{escape(team)}</b></td>{values}<td>{form_badges(form_value)}</td></tr>')
    st.markdown('<div class="table-wrap"><table class="league-table"><thead><tr>' + ''.join(f'<th>{x}</th>' for x in headings) +
                '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>', unsafe_allow_html=True)


def stat_values(df, club):
    games = team_matches(df, club)
    home = games.HomeTeam == club
    result = pd.DataFrame(index=games.index)
    for label, h, a in [('Gole zdobyte','FTHG','FTAG'),('Gole stracone','FTAG','FTHG'),('Strzały','HS','AS'),
                        ('Celne strzały','HST','AST'),('Rzuty rożne','HC','AC'),('Żółte kartki','HY','AY'),
                        ('Czerwone kartki','HR','AR'),('Faule','HF','AF')]:
        result[label] = np.where(home, games[h], games[a])
    return result


def render_stats_comparison(home, away, rows, decimals=2):
    result = [f'<div class="compare-clubs"><b>{escape(home)}</b><b>{escape(away)}</b></div>']
    for label, x, y in rows:
        total = x + y
        share = 100 * x / total if pd.notna(total) and total > 0 else None
        left = f'{x:.{decimals}f}'.replace('.', ',') if pd.notna(x) else '—'
        right = f'{y:.{decimals}f}'.replace('.', ',') if pd.notna(y) else '—'
        bar = (f'<span style="width:{share:.1f}%;background:#38b88a"></span>'
               f'<span style="width:{100-share:.1f}%;background:#5791e8"></span>' if share is not None else '')
        result.append(f'<div class="compare-line"><b>{left}</b><span class="compare-name">{escape(label)}</span><b>{right}</b></div>'
                      f'<div class="compare-bar" aria-hidden="true">{bar}</div>')
    st.markdown('<div class="compare">' + ''.join(result) + '</div>', unsafe_allow_html=True)


def comparison(df, h, a):
    left, right = stat_values(df, h).mean(), stat_values(df, a).mean()
    render_stats_comparison(h, a, ((label, left[label], right[label]) for label in left.index))


def render_recent(df, team, venue='Ogółem'):
    rows = []
    for x in recent_table(df, team, venue=venue).itertuples(index=False, name=None):
        dt,opponent,venue,score,result = x
        rows.append(f'<div class="mini-match"><small>{dt}</small><b>{escape(opponent)}</b><small>{venue}</small><b>{score}</b>{form_badges(result)}</div>')
    if not rows:
        st.caption('Brak rozegranych meczów dla tego wyboru.')
        return
    if len(rows) < 5:
        st.caption(f'Liczba dostępnych meczów: {len(rows)}')
    st.markdown('<div class="compare">' + ''.join(rows) + '</div>', unsafe_allow_html=True)


def _holm_rejections(p_values, alpha=.05):
    """Holm step-down over all five predeclared outcomes for one club."""
    rejected = set()
    for rank, (name, p_value) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        if p_value > alpha / (len(p_values) - rank):
            break
        rejected.add(name)
    return rejected


def _stratified_fisher(tables):
    """Exact conditional two-sided contrast; at most one observation per match."""
    distribution, observed = np.array([1.]), 0
    for team_hits, team_n, other_hits, other_n in tables:
        hits, total = team_hits + other_hits, team_n + other_n
        distribution = np.convolve(distribution, hypergeom.pmf(np.arange(team_n + 1), total, hits, team_n))
        observed += team_hits
    selected = distribution[observed]
    return min(1., float(distribution[distribution <= selected * (1 + 1e-12)].sum()))


def _context_cards(cards, played, at_home, at_away, rest, reference_home):
    # Assign one role to each reference match independent of the card outcomes.
    # Both sides from the same match never enter the same reference comparison.
    # Condition on venue and standardize the reference to the club's role mix.
    tables = []
    for field, role, single in (('HY', at_home, reference_home), ('AY', at_away, ~reference_home)):
        observed = cards.loc[role & played, field].dropna()
        comparison = cards.loc[rest & played & single, field].dropna()
        if len(observed) and not len(comparison):
            return None
        if len(observed):
            tables.append((int(observed.ge(2).sum()), len(observed),
                           int(comparison.ge(2).sum()), len(comparison)))
    team_n, other_n = sum(t[1] for t in tables), sum(t[3] for t in tables)
    if team_n < 15 or other_n < 40:
        return None
    other_rate = sum(n * h0/n0 for _, n, h0, n0 in tables) / team_n
    return (sum(t[0] for t in tables), team_n, sum(t[2] for t in tables), other_n,
            _stratified_fisher(tables), other_rate, 'Reszta ligi · wg miejsca')


def match_context_signals(current, home, away, kickoff):
    """One vetted historical contrast per club, against other games from earlier days of the same season."""
    match_day = warsaw_time(kickoff).tz_localize(None).normalize()
    season_start = pd.Timestamp(match_day.year - (match_day.month < 7), 7, 1)
    prior = current.loc[(current.Date >= season_start) & (current.Date < match_day)]
    goals = prior.reindex(columns=['FTHG', 'FTAG'])
    corners = prior.reindex(columns=['HC', 'AC'])
    cards = prior.reindex(columns=['HY', 'AY'])
    played = goals.notna().all(axis=1)
    events = {
        'Obie drużyny strzelały': goals.gt(0).all(axis=1).where(played),
        'Co najmniej 3 gole w meczu': goals.sum(axis=1, min_count=2).ge(3).where(played),
        'Co najmniej 10 rożnych w meczu': corners.sum(axis=1, min_count=2).ge(10).where(played & corners.notna().all(axis=1)),
        'Co najmniej 4 żółte kartki w meczu': cards.sum(axis=1, min_count=2).ge(4).where(played & cards.notna().all(axis=1)),
    }
    reference_home = pd.Series(
        [blake2b(f'{r.Date.isoformat()}|{r.HomeTeam}|{r.AwayTeam}'.encode(), digest_size=1).digest()[0] < 128
         for r in prior.itertuples(index=False)], index=prior.index, dtype=bool)
    signals = []
    for club in (home, away):
        at_home, at_away = prior.HomeTeam.eq(club), prior.AwayTeam.eq(club)
        involving = at_home | at_away
        if (involving & played).sum() < 15:
            continue
        tests = {}
        card_label = 'Co najmniej 2 żółte kartki dla klubu'
        for label, event in events.items():
            subgroup, rest = event[involving].dropna(), event[~involving].dropna()
            if len(subgroup) < 15 or len(rest) < 40:
                tests[label] = None
                continue
            hits, rest_hits = int(subgroup.sum()), int(rest.sum())
            p_value = fisher_exact([[hits, len(subgroup) - hits], [rest_hits, len(rest) - rest_hits]]).pvalue
            tests[label] = (hits, len(subgroup), rest_hits, len(rest), p_value,
                            rest_hits / len(rest), 'Reszta ligi')
        tests[card_label] = _context_cards(cards, played, at_home, at_away, ~involving, reference_home)
        passing = _holm_rejections({label: stats[4] if stats is not None else 1. for label, stats in tests.items()})
        candidates = []
        for label, stats in tests.items():
            if label not in passing or stats is None:
                continue
            hits, sample, rest_hits, rest_n, _, rest_rate, rest_label = stats
            delta = hits / sample - rest_rate
            if abs(delta) > .15:
                candidates.append((club, label, 'Dom i wyjazd', hits, sample, rest_hits, rest_n,
                                   rest_label, rest_rate, delta))
        if candidates:
            signals.append(max(candidates, key=lambda signal: abs(signal[-1])))
    return signals


BTTS_LABEL = 'Obie drużyny strzelą'


LEAGUE_TRENDS = {
    'Rożne · Over 9.5': ('HC', 'AC', 10),
    'Żółte kartki · Over 3.5': ('HY', 'AY', 4),
    'Gole · Over 2.5': ('FTHG', 'FTAG', 3),
    BTTS_LABEL: ('FTHG', 'FTAG', None),
}
LEAGUE_TREND_MIN = 8


def league_trend_summary(results, roster, event):
    """Count complete season matches once for the league, once per club."""
    h, a, threshold = LEAGUE_TRENDS[event]
    source = results.reindex(columns=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HC', 'AC', 'HY', 'AY'])
    played = source.dropna(subset=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])
    games = played.dropna(subset=[h, a])
    hits = games[h].gt(0) & games[a].gt(0) if threshold is None else (games[h] + games[a]).ge(threshold)
    appearances = pd.concat([games[side].rename('club').to_frame().assign(hit=hits)
                             for side in ('HomeTeam', 'AwayTeam')], ignore_index=True)
    stats = appearances.groupby('club', sort=False).hit.agg(['sum', 'size'])
    rows = [(team, int(stats.at[team, 'sum']), int(stats.at[team, 'size']))
            if team in stats.index else (team, 0, 0) for team in dict.fromkeys(roster)]
    rows.sort(key=lambda t: (t[2] == 0, -(t[1] / t[2] if t[2] else 0), -t[2], t[0].casefold()))
    return int(hits.sum()), len(games), len(played), rows


def render_league_trend(current, roster, ids, code):
    st.subheader('Tendencje ligi')
    event = st.selectbox('Zdarzenie w meczu', list(LEAGUE_TRENDS), key=f'league_trend_event_{code}')
    total_hits, total_n, played_n, rows = league_trend_summary(current, roster, event)
    if not total_n:
        st.caption('Brak kompletnych danych dla tego zdarzenia w bieżącym sezonie.')
        return
    baseline = total_hits / total_n
    st.markdown(f'<div class="trend-summary">Tło ligi: <strong>{baseline:.0%}</strong> · {total_hits}/{total_n} meczów</div>',
                unsafe_allow_html=True)
    if played_n > total_n:
        st.caption(f'Pominięto {played_n - total_n} meczów z brakującymi danymi.')
    featured = [row for row in rows if row[2] >= LEAGUE_TREND_MIN][:6]
    if featured:
        st.caption('Najwyższe odsetki · pionowa kreska oznacza tło ligi')
        items = []
        for club, hits, sample in featured:
            rate = hits / sample
            items.append(
                f'<li class="trend-row"><div class="trend-line">'
                f'<span class="trend-team">{crest(ids.get(club))}<b>{escape(club)}</b></span>'
                f'<span class="trend-value">{rate:.0%} <small>({hits}/{sample})</small></span></div>'
                f'<div class="trend-track" aria-hidden="true"><span class="trend-fill" style="width:{rate:.2%}"></span>'
                f'<span class="trend-reference" style="left:clamp(0px,{baseline:.2%},calc(100% - 2px))"></span></div></li>'
            )
        st.markdown('<ul class="trend-list">' + ''.join(items) + '</ul>', unsafe_allow_html=True)
    else:
        st.caption(f'Porównanie klubów pojawi się po co najmniej {LEAGUE_TREND_MIN} meczach z danymi.')
    with st.expander('Wszystkie kluby i liczebności'):
        data = [(club, f'{hits/sample:.0%}' if sample else 'Brak danych',
                 f'{hits}/{sample}' if sample else '—') for club, hits, sample in rows]
        compact_table(pd.DataFrame(data, columns=['Klub', 'Odsetek', 'Mecze']))
    st.caption('Bieżący sezon, dom i wyjazd. To częstość w rozegranych meczach, nie prognoza.')


def render_match_context_signals(signals):
    st.markdown('**Co wyróżnia drużyny**')
    if not signals:
        st.caption('Na razie bez wyraźnych różnic na tle ligi.')
        return
    cards = []
    for club, label, scope, hits, sample, league_hits, league_sample, league_label, league_rate, delta in signals:
        direction = 'częściej' if delta > 0 else 'rzadziej'
        size = f'n={league_sample}' if label.endswith('dla klubu') else f'{league_hits}/{league_sample}'
        cards.append(f'<div class="context-signal"><strong class="context-signal-title">{escape(club)} · {escape(label)}</strong>'
                     f'<small class="context-signal-scope">{scope} · {direction} niż w pozostałych meczach ligi</small>'
                     f'<div class="context-signal-values"><span>Klub <strong>{hits/sample:.0%}</strong> <small>({hits}/{sample})</small></span>'
                     f'<span>{league_label} <strong>{league_rate:.0%}</strong> <small>({size})</small></span></div></div>')
    st.markdown('<div class="context-signals">' + ''.join(cards) + '</div>', unsafe_allow_html=True)
    st.caption('Bieżący sezon, tylko wcześniejsze dni. Porównanie pomija mecze badanego klubu po stronie ligi. To historia, nie prognoza.')


def narrative(df, team):
    values = stat_values(df,team)
    if values.empty:
        return ['Brak zakończonych spotkań bieżącego sezonu.']
    last = values.head(5)
    gf,ga = values['Gole zdobyte'].mean(),values['Gole stracone'].mean()
    points = 3*int((last['Gole zdobyte']>last['Gole stracone']).sum()) + int((last['Gole zdobyte']==last['Gole stracone']).sum())
    text = [f'W ostatnich {len(last)} meczach klub zdobył {points} z {3*len(last)} możliwych punktów.',
            f'Bilans bramkowy w sezonie: średnio {gf:.2f} gola zdobytego oraz {ga:.2f} straconego na mecz.']
    for metric in ['Celne strzały','Rzuty rożne','Żółte kartki']:
        series = values[metric].dropna()
        if not series.empty:
            text.append(f'{metric}: średnio {series.mean():.2f} w {len(series)} meczach z dostępnymi danymi.')
    text.append(f'Próba: {len(values)} rozegranych spotkań. Opis dotyczy historii, nie rozstrzyga wyniku następnego meczu.')
    return text


def observed_distribution(values, metric):
    values = values[metric].dropna()
    if values.empty:
        return pd.DataFrame(), 0, np.nan, np.nan
    count = len(values)
    freq = values.value_counts(normalize=True).sort_index()*100
    freq.index = freq.index.astype(int).astype(str)
    avg = values.mean()
    stderr = values.std(ddof=1)/np.sqrt(count) if count > 1 else np.nan
    return freq.to_frame('Częstość historyczna (%)'), count, avg, stderr


def display_distribution(df, club, metric):
    dist, n, avg, se = observed_distribution(stat_values(df,club), metric)
    if dist.empty:
        st.caption('Brak danych dla tej statystyki.')
        return
    st.markdown(f'<div class="stats-grid"><div class="stats-tile"><small>Średnia historyczna</small><strong>{avg:.2f}</strong></div>'
                f'<div class="stats-tile"><small>Liczba meczów</small><strong>{n}</strong></div>'
                f'<div class="stats-tile"><small>Błąd standardowy średniej</small><strong>{f"{se:.2f}" if pd.notna(se) else "—"}</strong></div></div>',unsafe_allow_html=True)
    maximum = dist.iloc[:, 0].max()
    bars = []
    for value, share in dist.iloc[:, 0].items():
        bars.append(f'<div class="history-bar"><span>{escape(str(value))}</span>'
                    f'<span class="history-track"><i style="width:{100 * share / maximum:.6f}%"></i></span>'
                    f'<span>{share:.1f}%</span></div>')
    st.markdown(f'<div class="history-bars"><div class="history-labels"><b>{escape(metric)}</b>'
                '<b>Odsetek meczów [%]</b></div>' + ''.join(bars) + '</div>', unsafe_allow_html=True)
    st.caption('Częstości w rozegranych meczach. Błąd standardowy opisuje zmienność estymowanej średniej, nie pewność wyniku przyszłego spotkania.')


def historical_score_profile(df):
    """Opisowy model Poissona z korektą Dixon-Colesa dla całej historii ligi."""
    if df.empty:
        return None
    h,a = float(df.FTHG.mean()),float(df.FTAG.mean())
    n = 7
    probs = np.outer(poisson.pmf(np.arange(n),h),poisson.pmf(np.arange(n),a))
    # Znak korekty zgodny z oryginalnym modelem: 0:0 i 1:1 zyskują przy ujemnym rho.
    obs00 = ((df.FTHG==0)&(df.FTAG==0)).mean()
    obs11 = ((df.FTHG==1)&(df.FTAG==1)).mean()
    estimates = []
    if probs[0,0]>0 and h*a>0:
        estimates.append((1-obs00/probs[0,0])/(h*a))
    if probs[1,1]>0:
        estimates.append(1-obs11/probs[1,1])
    rho = float(np.clip(np.mean(estimates),-.25,0)) if estimates else 0.
    for i,j,scale in [(0,0,1-h*a*rho),(0,1,1+h*rho),(1,0,1+a*rho),(1,1,1-rho)]:
        probs[i,j] *= max(scale,0.)
    mass = probs.sum()
    if mass<=0:
        return None
    probs /= mass
    actual = df.groupby(['FTHG','FTAG']).size()/len(df)
    matrix = pd.DataFrame(probs*100,index=range(n),columns=range(n))
    return matrix, actual, len(df)


def historical_count_chart(df, h, a, metric):
    """Liczebności zaobserwowanych wartości, bez progów i prognoz."""
    data = {}
    counts = {}
    for club in (h, a):
        series = stat_values(df, club)[metric].dropna()
        if not series.empty:
            data[club] = series.astype(int).value_counts().sort_index()
            counts[club] = (len(series), float(series.mean()), float(series.std(ddof=1)) if len(series)>1 else np.nan)
    if not data:
        return pd.DataFrame(), counts
    chart = pd.DataFrame(data).fillna(0).sort_index().astype(int)
    chart.index.name = 'Liczba zdarzeń w meczu'
    return chart, counts


def render_history_charts(df, h, a, widget_key):
    metric = st.selectbox('Statystyka historyczna',
                          ['Gole zdobyte', 'Rzuty rożne', 'Żółte kartki', 'Celne strzały'], key=widget_key)
    st.caption('Bieżący sezon przed spotkaniem. Odsetek meczów z daną liczbą zdarzeń, osobno dla każdej drużyny.')
    chart, counts = historical_count_chart(df, h, a, metric)
    if chart.empty:
        st.info('Brak danych dla obu drużyn (n = 0).')
        return
    headers = []
    for club in (h, a):
        n, mean, sd = counts.get(club, (0, None, None))
        summary = 'Brak danych · n = 0'
        if n:
            spread = f'{sd:.2f}' if pd.notna(sd) else '—'
            summary = f'n = {n}<br>Śr. {mean:.2f} · odch. {spread}'
        headers.append(f'<th scope="col">{escape(club)}<small>{summary}</small></th>')
    rows = []
    for value, frequencies in chart.iterrows():
        cells = []
        for club in (h, a):
            if club not in counts:
                cells.append('<td>—</td>')
                continue
            share = 100 * frequencies[club] / counts[club][0]
            display = f'{share:.1f}'.replace('.', ',')
            cells.append(f'<td>{display}%<span class="history-track" aria-hidden="true">'
                         f'<i style="width:{share:.5f}%"></i></span></td>')
        rows.append(f'<tr><th scope="row">{value}</th>{"".join(cells)}</tr>')
    st.markdown('<div class="compare"><table class="match-history-shares"><thead><tr><th scope="col">Liczba</th>'
                + ''.join(headers) + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>',
                unsafe_allow_html=True)


def render_score_review(df, row):
    """Analiza po meczu: odniesienie wyniku do opisowego modelu ligi."""
    if row.Status != 'FINISHED':
        st.info('Porównanie z modelem historycznym będzie dostępne po zakończeniu spotkania.')
        return
    if len(df) < 10:
        st.caption('Za mało wcześniejszych wyników ligowych do porównania (minimum 10).')
        return
    profile = historical_score_profile(df)
    if profile is None:
        st.caption('Brak danych do modelu.')
        return
    matrix, _, n = profile
    i,j = np.unravel_index(matrix.to_numpy().argmax(),matrix.shape)
    st.markdown(f'<div class="model-panel"><h4>Poisson + Dixon-Coles · analiza po spotkaniu</h4>'
                f'<div class="model-row"><div class="model-cell"><div class="model-label">Najczęstszy wynik w modelu ligi</div><div class="model-number">{i}:{j}</div></div>'
                f'<div class="model-cell"><div class="model-label">Wynik rzeczywisty</div><div class="model-number">{escape(row.Wynik)}</div></div></div></div>',unsafe_allow_html=True)
    st.caption(f'Model opisuje wcześniejsze {n} zakończonych spotkań całej ligi. Nie stanowi przewidywania wyniku tej pary.')
    left,right = st.columns(2)
    left.metric('Średnia goli gospodarzy',f'{df.FTHG.mean():.2f}')
    right.metric('Średnia goli gości',f'{df.FTAG.mean():.2f}')


def count_dispersion_size(totals):
    mean, variance = totals.mean(), totals.var()
    return float(mean ** 2 / (variance - mean)) if variance > mean > 0 else None


def count_distribution(rate, dispersion_size=None):
    if dispersion_size and rate > 0:
        return nbinom(dispersion_size, dispersion_size / (dispersion_size + rate))
    return poisson(rate)


def typical_count_range(model):
    """Integer interval between the 15th and 85th percentiles and its full mass."""
    lower, upper = (int(value) for value in model.ppf([0.15, 0.85]))
    return lower, upper, float(model.cdf(upper) - model.cdf(lower - 1))


def forecast_count_model(label, estimate):
    dispersion = estimate[6] if label == 'Rzuty rożne' else None
    return count_distribution(sum(estimate[:2]), dispersion)


def forecast_counts(history, home, away, kickoff, tau, columns):
    home_count, away_count = columns
    games = history.loc[history.Date < kickoff.normalize()].dropna(subset=list(columns))
    games = games[(games[home_count] >= 0) & (games[away_count] >= 0)]
    if len(games) < 20:
        return None

    age = (kickoff - games.Date).dt.total_seconds() / 86400
    weights = np.exp(-age / tau).clip(lower=0.01)
    home_games = games.HomeTeam == home
    away_games = games.AwayTeam == away
    if not home_games.any() or not away_games.any():
        return None

    def estimate(column, attack, defence):
        league_mean = np.average(games[column], weights=weights)

        def factor(mask):
            sample = weights[mask]
            prior_weight = 5 * weights.max()
            return (games.loc[mask, column].dot(sample) + prior_weight * league_mean) / (
                sample.sum() + prior_weight
            )

        if league_mean == 0:
            return 0.0
        return float(factor(attack) * factor(defence) / league_mean)

    return (
        estimate(home_count, home_games, away_games),
        estimate(away_count, away_games, home_games),
        int(home_games.sum()),
        int(away_games.sum()),
        float(np.average(games[home_count], weights=weights)),
        float(np.average(games[away_count], weights=weights)),
        count_dispersion_size(games[home_count] + games[away_count]),
        games.Date.min(), games.Date.max(),
    )


def forecast_goals(history, home, away, kickoff, tau, *, use_form=True, small_sample_shrink=None):
    """Adapt the original venue, recent form and shots-on-target goal model."""
    games = history.loc[history.Date < kickoff.normalize()].dropna(subset=['FTHG', 'FTAG'])
    at_home = games[games.HomeTeam == home]
    away_games = games[games.AwayTeam == away]
    if len(games) < 20 or at_home.empty or away_games.empty:
        return None

    def mean(sample, field):
        valid = sample.dropna(subset=[field])
        if valid.empty:
            return np.nan
        age = (kickoff - valid.Date).dt.total_seconds() / 86400
        return float(np.average(valid[field], weights=np.exp(-age / tau).clip(lower=0.01)))

    def form_factor(team):
        recent = games[(games.HomeTeam == team) | (games.AwayTeam == team)].nlargest(5, 'Date')
        goal_margin = np.where(recent.HomeTeam == team, recent.FTHG - recent.FTAG, recent.FTAG - recent.FTHG)
        return float(np.clip(1 + 0.03 * np.sign(goal_margin).sum(), 0.85, 1.15))

    def rate(team, attack, defence, goals, shots, shrink):
        league_rate = max(mean(games, goals), 0.5)
        attacking_rate = mean(attack, goals)
        league_shots, team_shots = mean(games, shots), mean(attack, shots)
        if league_shots > 0 and np.isfinite(team_shots):
            attacking_rate = 0.70 * attacking_rate + 0.30 * team_shots * league_rate / league_shots
        if small_sample_shrink is not None and min(len(attack), len(defence)) < 30:
            shrink = small_sample_shrink
        raw_rate = attacking_rate * mean(defence, goals) / league_rate * (form_factor(team) if use_form else 1.0)
        return float(np.clip((1 - shrink) * raw_rate + shrink * league_rate, 0.3, 4.5))

    return (
        rate(home, at_home, away_games, 'FTHG', 'HST', 0.10),
        rate(away, away_games, at_home, 'FTAG', 'AST', 0.20),
        len(at_home), len(away_games), mean(games, 'FTHG'), mean(games, 'FTAG'),
    )


def score_matrix(home_rate, away_rate):
    """Joint score probabilities with the original Dixon–Coles low-score correction."""
    values = np.arange(21)
    matrix = np.outer(poisson.pmf(values, home_rate), poisson.pmf(values, away_rate))
    rho = -0.13
    matrix[:2, :2] *= [
        [1 - home_rate * away_rate * rho, 1 + home_rate * rho],
        [1 + away_rate * rho, 1 - rho],
    ]
    return matrix / matrix.sum()


def goal_total_distribution(matrix):
    indices = np.indices(matrix.shape).sum(axis=0).ravel()
    probabilities = np.bincount(indices, weights=matrix.ravel())
    return rv_discrete(values=(np.arange(len(probabilities)), probabilities))


def goal_outcomes(matrix):
    return float(np.tril(matrix, -1).sum()), float(np.trace(matrix)), float(np.triu(matrix, 1).sum())


def leading_scores(matrix):
    """Return up to three exact scores, ordered by joint probability."""
    order = np.argsort(-matrix, axis=None, kind='stable')[:3]
    scores = (np.unravel_index(index, matrix.shape) for index in order)
    return [(int(h), int(a), matrix[h, a]) for h, a in scores if matrix[h, a] > 0]


def representative_score(matrix, home_rate, away_rate):
    scores = leading_scores(matrix)
    if scores[0][2] - scores[2][2] < 0.04:
        home, away = round(home_rate), round(away_rate)
        return home, away, float(matrix[home, away])
    return scores[0]


FORECAST_METRICS = (
    ('Rzuty rożne', ('HC', 'AC'), 16),
    ('Żółte kartki', ('HY', 'AY'), 10),
    ('Gole', ('FTHG', 'FTAG'), 8),
)


def match_forecasts(history, home, away, kickoff, tau):
    return {label: (forecast_goals(history, home, away, kickoff, tau) if label == 'Gole'
                    else forecast_counts(history, home, away, kickoff, tau, fields))
            for label, fields, _ in FORECAST_METRICS}


def forecast_distribution_chart(distribution):
    counts = distribution.index.tolist()
    match = distribution['Model meczu']
    league = distribution['Model ligowy']
    chart = go.Figure([
        go.Bar(
            name='Model meczu', x=match, y=counts, orientation='h',
            marker_color='#269d86', width=0.56,
            text=[f'{p:.1f}%' if p >= 0.1 else '' for p in match],
            textposition='outside', cliponaxis=False,
            hovertemplate='%{y} · Model meczu: %{x:.2f}%<extra></extra>',
        ),
        go.Scatter(
            name='Model ligowy', x=league, y=counts, mode='markers',
            marker=dict(symbol='diamond', size=9, color='#f4a641', line=dict(width=1, color='#754100')),
            hovertemplate='%{y} · Model ligowy: %{x:.2f}%<extra></extra>',
        ),
    ])
    chart.update_xaxes(title='Prawdopodobieństwo', ticksuffix='%',
                       range=[0, min(115, distribution.to_numpy().max() * 1.28)],
                       gridcolor='rgba(128, 128, 128, 0.20)', fixedrange=True)
    chart.update_yaxes(title='Liczba zdarzeń', type='category', categoryorder='array',
                       categoryarray=counts, autorange='reversed', fixedrange=True)
    chart.update_layout(height=max(340, 24 * len(counts) + 115), margin=dict(l=12, r=28, t=48, b=55),
                        legend=dict(orientation='h', x=0, y=1.02, yanchor='bottom'),
                        hovermode='closest')
    return chart


def format_count_span(lower, upper):
    return str(lower) if lower == upper else f'{lower}–{upper}'


def format_typical_range(model):
    lower, upper, probability = typical_count_range(model)
    return f'{format_count_span(lower, upper)} · {probability:.1%}'


COUNT_THRESHOLDS = {'Rzuty rożne': (8, 9, 10, 11, 12), 'Żółte kartki': (3, 4, 5), 'Gole': (1, 2, 3, 4, 5)}
DEFAULT_EVENT_THRESHOLDS = {'Gole': 3, 'Rzuty rożne': 10, 'Żółte kartki': 4}


def over_line(threshold):
    """Label for the smallest included whole number of events."""
    return f'Over {threshold - 0.5:.1f}'


def league_threshold_counts(league_results, kickoff, fields, threshold):
    # Season results contain dates, not reliable finish times. Exclude the whole match day.
    match_day = warsaw_time(kickoff).tz_localize(None).normalize()
    prior = league_results.loc[league_results.Date < match_day, list(fields)].dropna()
    hits = prior.gt(0).all(axis=1) if threshold is None else prior.sum(axis=1).ge(threshold)
    return int(hits.sum()), len(prior)


def btts_probability(matrix):
    return float(matrix[1:, 1:].sum()) if matrix is not None else None


def btts_chance(matrix):
    chance = btts_probability(matrix)
    return 'Brak danych' if chance is None else f'{chance:.1%}'.replace('.', ',')


def render_match_forecast(forecasts, home, away, kickoff, market_visible=False,
                          fixture_id=None, card_visible=False, league_results=None, goal_matrix=None):
    widget_id = f'fixture_{int(fixture_id)}' if pd.notna(fixture_id) else f'{home}_{away}_{kickoff.isoformat()}'
    goals = forecasts['Gole']
    matrix = goal_matrix if goal_matrix is not None else (score_matrix(*goals[:2]) if goals is not None else None)
    match_models = {}
    st.markdown('**Szanse na zdarzenia**')
    tiles = []
    for label, threshold in DEFAULT_EVENT_THRESHOLDS.items():
        estimate = forecasts[label]
        if estimate is None:
            chance = 'Brak danych'
        else:
            model = (goal_total_distribution(matrix) if label == 'Gole'
                     else forecast_count_model(label, estimate))
            match_models[label] = model
            chance = f'{model.sf(threshold - 1):.1%}'.replace('.', ',') + ' szans'
        tiles.append(f'<div class="stats-tile forecast-tile"><small>{label}</small>'
                     f'<strong class="over-line">{over_line(threshold)}</strong><small>{chance}</small></div>')
    chance = btts_chance(matrix)
    if matrix is not None:
        chance += ' szans'
    tiles.append(f'<div class="stats-tile forecast-tile forecast-btts"><small>Gole</small>'
                 f'<strong>{BTTS_LABEL}</strong><small>{chance}</small></div>')
    st.markdown('<div class="stats-grid forecast-grid">' + ''.join(tiles) + '</div>', unsafe_allow_html=True)
    if league_results is not None:
        hits, sample = league_threshold_counts(league_results, kickoff, ('FTHG', 'FTAG'), None)
        if sample:
            st.caption(f'{BTTS_LABEL} · w lidze przed meczem: {hits / sample:.0%} ({hits}/{sample} meczów).')

    if matrix is not None:
        probabilities = goal_outcomes(matrix)
        outcomes = ''.join(
            f'<div class="outcome"><small>{name}</small><strong>{probability:.1%}</strong></div>'
            for name, probability in zip(('Wygrana gospodarzy', 'Remis', 'Wygrana gości'), probabilities)
        )
        if not market_visible and not card_visible:
            st.markdown(f'<div class="outcome-grid forecast-outcomes">{outcomes}</div>', unsafe_allow_html=True)
        scores = leading_scores(matrix)
        score_text = ' · '.join(f'{h}:{a} ({p:.1%})' for h, a, p in scores)
        st.markdown(f'<div class="match-detail-meta">Trzy najczęstsze wyniki: {score_text}</div>', unsafe_allow_html=True)

    ordered_metrics = sorted(FORECAST_METRICS, key=lambda item: tuple(DEFAULT_EVENT_THRESHOLDS).index(item[0]))
    for tab, (label, fields, tail) in zip(st.tabs([item[0] for item in ordered_metrics]), ordered_metrics):
        with tab:
            estimate = forecasts[label]
            if estimate is None:
                st.caption('Za mało danych. Potrzeba 20 meczów ligowych z tą statystyką '
                           'i wcześniejszego meczu każdej drużyny w odpowiedniej roli.')
                continue
            home_n, away_n, league_home, league_away = estimate[2:6]
            counts = [str(n) for n in range(tail)] + [f'{tail}+']
            distribution = pd.DataFrame(index=pd.Index(counts, name='Liczba zdarzeń'))
            match_model = match_models[label]
            league_model = count_distribution(league_home + league_away)
            for series, model in [('Model meczu', match_model), ('Model ligowy', league_model)]:
                distribution[series] = 100 * np.append(model.pmf(np.arange(tail)), model.sf(tail - 1))
            st.markdown(f'**Typowy zakres: {format_typical_range(match_model)}**')
            options = COUNT_THRESHOLDS[label]
            threshold = st.select_slider(
                'Próg łącznie', options=options,
                value=DEFAULT_EVENT_THRESHOLDS[label], format_func=over_line,
                key=f'threshold_{widget_id}_{label}')
            chance = f'{match_model.sf(threshold - 1):.1%}'.replace('.', ',')
            st.markdown(f'<div class="compact-prob"><span>{over_line(threshold)}</span><strong>{chance}</strong></div>', unsafe_allow_html=True)
            if league_results is not None:
                hits, sample = league_threshold_counts(league_results, kickoff, fields, threshold)
                if sample:
                    st.caption(f'W tej lidze przed meczem: {hits / sample:.0%} · {hits} z {sample} spotkań w tym sezonie.')
                else:
                    st.caption('W tej lidze przed meczem: brak danych dla tej statystyki.')
            home_mean, away_mean, total_mean = (
                f'{value:.1f}'.replace('.', ',') for value in (*estimate[:2], sum(estimate[:2]))
            )
            st.caption(f'Oczekiwana liczba: {total_mean} łącznie · gospodarze {home_mean} · goście {away_mean}')
            leaders = distribution['Model meczu'].nlargest(3)
            leader_text = ' · '.join(f'{count} ({probability:.1f}%)' for count, probability in leaders.items())
            st.plotly_chart(forecast_distribution_chart(distribution), use_container_width=True,
                            config={'displayModeBar': False},
                            key=f'forecast_{widget_id}_{label}')
            dispersion = ' Model rożnych uwzględnia większą zmienność.' if label == 'Rzuty rożne' and estimate[6] is not None else ''
            context = (f'Próba: {home_n} spotkań gospodarzy u siebie i {away_n} spotkań gości na wyjeździe. '
                       f'Średnia ligowa łącznie: {league_home + league_away:.1f}.')
            if label != 'Gole':
                start, end = estimate[7:9]
                context += f' Okres danych ligowych: {start:%d.%m.%Y} – {end:%d.%m.%Y}.'
            st.markdown(f'<div class="match-detail-meta"><details><summary>Szczegóły modelu</summary>'
                        f'<p>Najczęstsze: {escape(leader_text)}</p>'
                        f'</details><p>{escape(context + dispersion)}</p></div>', unsafe_allow_html=True)


def match_summary(forecasts, before, home, away):
    """Krótka narracja wyłącznie na podstawie danych sprzed spotkania."""
    goals = forecasts.get('Gole')
    if goals is None or not np.isfinite(goals[:2]).all():
        return None
    h_rate, a_rate = goals[:2]
    matrix = score_matrix(h_rate, a_rate)
    probabilities = goal_outcomes(matrix)
    ph, pd_, pa = probabilities
    best = int(np.argmax(probabilities))
    ordered = sorted(probabilities, reverse=True)
    if ordered[0] - ordered[1] < 0.08:
        opening = 'Model wskazuje wyrównane spotkanie, bez wyraźnego faworyta.'
    elif best == 1:
        opening = f'Remis jest najbardziej prawdopodobnym rozstrzygnięciem ({pd_:.1%}).'
    else:
        club, p = (home, ph) if best == 0 else (away, pa)
        strength = 'wyraźnym' if p >= 0.60 else 'lekkim' if p < 0.45 else ''
        opening = f'{club} jest {strength + " " if strength else ""}faworytem modelu ({p:.1%} szans na wygraną).'
    if abs(h_rate - a_rate) >= 0.35:
        attack = home if h_rate > a_rate else away
        second = f'Większy potencjał bramkowy ma {attack} ({h_rate:.1f} : {a_rate:.1f} oczekiwanych goli, gospodarze : goście).'
    else:
        second = f'Potencjał bramkowy obu drużyn jest podobny ({h_rate:.1f} : {a_rate:.1f}).'
    hf, af = form(before, home), form(before, away)
    hp, ap = 3 * hf.count('W') + hf.count('D'), 3 * af.count('W') + af.count('D')
    context = ''
    if len(hf) == len(af) == 5 and abs(hp - ap) >= 4:
        club = home if hp > ap else away
        context = f'Lepszą formę ma {club} ({max(hp, ap)} pkt wobec {min(hp, ap)} w ostatnich 5 meczach).'
    else:
        corners = forecasts.get('Rzuty rożne')
        if corners is not None and np.isfinite(corners[:2]).all():
            context = f'Model oczekuje łącznie około {sum(corners[:2]):.1f} rzutów rożnych.'
        else:
            cards = forecasts.get('Żółte kartki')
            if cards is not None and np.isfinite(cards[:2]).all():
                context = f'Oczekiwana liczba żółtych kartek: {sum(cards[:2]):.1f}.'
    gh, ga, p_score = leading_scores(matrix)[0]
    note = ('Szansa wygranej drużyny obejmuje wszystkie zwycięskie wyniki. '
            'Dlatego nawet gdy najczęstszy jest remis 1:1, jedna z drużyn może być faworytem.')
    return {
        'text': ' '.join(x for x in (opening, second, context) if x),
        'score': f'{gh}:{ga}',
        'score_probability': p_score, 'note': note,
    }


def render_match_summary(forecasts, before, home, away):
    st.markdown('**Analiza i predykcja**')
    summary = match_summary(forecasts, before, home, away)
    if summary is None:
        st.caption('Za mało danych do przygotowania analizy przedmeczowej.')
        return
    st.markdown(f'<div class="match-summary"><p>{escape(summary["text"])}</p></div>',
                unsafe_allow_html=True)



def league_market(code):
    try:
        secret = st.secrets.get('ODDS_API_KEY', '')
    except Exception:
        secret = ''
    key = str(secret or os.getenv('ODDS_API_KEY', '') or st.session_state.get('ODDS_API_KEY', '')).strip()
    if not key:
        st.caption('Kursy niedostępne · brak klucza API.')
        return None
    # Clicking reruns this view. Both the brief retry cache and provider TTL still apply.
    st.button('↻ Odśwież kursy ligi', key=f'odds_{code}')
    result, cached = _market_fetch(code, 'predykcje.db', key)
    if not result.get('ok'):
        st.caption('Kursy ligi niedostępne.')
        return None
    fetched = result.get('fetched_at') or result.get('cached_at')
    stamp = pd.to_datetime(fetched, utc=True, errors='coerce')
    when = warsaw_time(stamp.tz_convert(None)).strftime('%d.%m %H:%M %Z') if pd.notna(stamp) else 'czas nieznany'
    st.caption(f'Kursy ligi · ostatnie pobranie: {when}')
    return result, cached


def render_market_odds(row, forecasts, snapshot):
    if not snapshot or row.Status not in ('SCHEDULED', 'TIMED') or row.Data <= pd.Timestamp.now(tz='UTC').tz_localize(None):
        return
    st.markdown('**Kursy rynkowe · 1X2**')
    result, cached = snapshot
    try:
        import odds_api as oa
        h, a = row.Gospodarz, row.Gość
        roster = [h, a]
        matched = {}
        for (api_h, api_a), odds in cached.items():
            kickoff = pd.to_datetime(odds.get('commence_ts'), utc=True, errors='coerce')
            if pd.isna(kickoff) or abs(kickoff.tz_convert(None) - row.Data) > pd.Timedelta(hours=3):
                continue
            if (match_name([api_h, oa.map_api_to_model(api_h)], roster) == h
                    and match_name([api_a, oa.map_api_to_model(api_a)], roster) == a):
                matched[(api_h, api_a)] = odds
        odds = next(iter(matched.values())) if len(matched) == 1 else None
        if not odds:
            st.info('Brak jednoznacznie dopasowanych kursów dla tego spotkania i terminu.')
            return
        prices = np.asarray([odds['odds_h'], odds['odds_d'], odds['odds_a']], dtype=float)
        if not np.isfinite(prices).all() or (prices <= 1).any():
            st.warning('API zwróciło niekompletne lub nieprawidłowe kursy 1X2.')
            return
    except Exception:
        st.error('Nie udało się odczytać kursów z API lub lokalnego cache.')
        return
    raw = 1 / prices
    market = raw / raw.sum()
    goals = forecasts.get('Gole')
    probabilities = goal_outcomes(score_matrix(*goals[:2])) if goals else [None] * 3
    tiles = []
    for label, price, implied, fair, p in zip(('1 · Gospodarz', 'X · Remis', '2 · Gość'), prices, raw, market, probabilities):
        comparison_html = '<small>Brak prognozy modelu</small>'
        if p is not None:
            comparison_html = f'<small>Model {p:.1%}</small>'
        tiles.append(f'<div class="outcome"><small>{label}</small><strong>{price:.2f}</strong>'
                     f'<small>Rynek {fair:.1%}</small>'
                     f'{comparison_html}</div>')
    st.markdown('<div class="outcome-grid market-grid">' + ''.join(tiles) + '</div>', unsafe_allow_html=True)
    fetched = result.get('fetched_at') or result.get('cached_at') or 'nieznany'
    timestamp = pd.to_datetime(fetched, utc=True, errors='coerce')
    short_time = timestamp.tz_convert('Europe/Warsaw').strftime('%d.%m %H:%M') if not pd.isna(timestamp) else '—'
    bookmaker = escape(str(odds.get('bookmaker', '—')))
    raw_text = ' · '.join(f'{label}: {p:.1%}' for label, p in zip(('1', 'X', '2'), raw))
    source = 'cache' if result.get('from_cache') else 'API'
    st.markdown(f'<div class="match-detail-meta">{bookmaker} · {short_time} · {source}'
                f'<details><summary>Źródło i objaśnienia</summary><p>The Odds API · Pobrano: {escape(str(fetched))}'
                f' · Marża: {(raw.sum()-1):.1%}.</p><p>Implikowane z marżą: {raw_text}.</p>'
                '<p>Rynek = prawdopodobieństwo bez marży. '
                '</p></details></div>', unsafe_allow_html=True)
    return tuple(prices)


@st.cache_data(ttl=60, show_spinner=False)
def _market_fetch(code, db, key):
    try:
        import odds_api as oa
        result = oa.fetch_odds(code, db, key)
        return {'ok': result.get('ok'), 'fetched_at': result.get('fetched_at'),
                'cached_at': result.get('cached_at'), 'from_cache': result.get('from_cache')}, (
            oa.get_cached_odds(code, db) if result.get('ok') else {})
    except Exception:
        return {'ok': False}, {}


def archive_backend():
    dsn = os.getenv('ZIPYBETS_FORECAST_DATABASE_URL')
    path = os.getenv('ZIPYBETS_FORECAST_DB')
    if dsn:
        return lambda fixture, kickoff, payload=None: postgres_observation(dsn, fixture, kickoff, payload)
    if path and os.path.isabs(path):
        return lambda fixture, kickoff, payload=None: observation(path, fixture, kickoff, payload)
    return None


def archive_payload(row, forecasts, current, now):
    if (pd.isna(row.FixtureID) or pd.isna(row.Data) or row.Data <= now
            or row.Status not in ('TIMED', 'SCHEDULED') or row.Wynik != '—'
            or getattr(row, 'Unmapped', ()) or not any(forecasts.values())):
        return None
    if ((current.HomeTeam == row.Gospodarz) & (current.AwayTeam == row.Gość)
            & (current.Date == row.Data.normalize())).any():
        return None
    payload = {label: list(value[:2]) if value else None for label, value in forecasts.items()}
    goals = forecasts['Gole']
    payload['1X2'] = goal_outcomes(score_matrix(*goals[:2])) if goals else None
    return payload


def archive_candidates(schedule, now, hours=72):
    if schedule.empty:
        return schedule
    return schedule.loc[schedule.Status.eq('TIMED') & schedule.Wynik.eq('—')
                        & schedule.FixtureID.notna() & schedule.Data.gt(now)
                        & schedule.Data.le(now + pd.Timedelta(hours=hours))]


def archive_pending(row, forecasts, current, code, now, backend):
    payload = archive_payload(row, forecasts, current, now)
    if payload is None:
        return None
    kickoff = row.Data.strftime('%Y-%m-%dT%H:%M:%S.000Z')
    return backend(f'football-data.org/{code}/{int(row.FixtureID)}', kickoff, payload)


def render_observation(row, current, code):
    st.markdown('**Przed meczem / po meczu**')
    backend = archive_backend()
    if pd.isna(row.FixtureID) or backend is None:
        st.caption('Brak potwierdzonego zapisu przedmeczowego.')
        return
    kickoff = row.Data.strftime('%Y-%m-%dT%H:%M:%S.000Z')
    try:
        record = backend(f'football-data.org/{code}/{int(row.FixtureID)}', kickoff)
    except ForecastDatabaseError as exc:
        st.caption(str(exc))
        return
    except (OSError, sqlite3.Error, ValueError):
        st.caption('Magazyn prognoz jest niedostępny.')
        return
    if not record:
        st.caption('Brak zapisu sprzed rozpoczęcia spotkania.')
        return
    saved, version, data = record
    st.caption(f'Zapis UTC: {saved} · {version}')
    chances = data['1X2']
    before = ' / '.join(f'{p:.1%}' for p in chances) if chances else 'Brak'
    rows = [{'Miara': '1 / X / 2', 'Przed meczem': before, 'Po meczu': row.Wynik}]
    game = current[(current.HomeTeam == row.Gospodarz) & (current.AwayTeam == row.Gość)
                   & (current.Date == row.Data.normalize())]
    for label, fields, _ in FORECAST_METRICS:
        actual = game.iloc[0][list(fields)] if len(game) == 1 else None
        rows.append({'Miara': label, 'Przed meczem': f'{sum(data[label]):.1f}' if data[label] else 'Brak',
                     'Po meczu': str(int(actual.sum())) if actual is not None and actual.notna().all() else 'Brak'})
    st.dataframe(pd.DataFrame(rows), hide_index=True)



def render_match_statistics(row, current, before, tau, key):
    h, a = row.Gospodarz, row.Gość
    if row.Status == 'FINISHED':
        actual = current[(current.HomeTeam == h) & (current.AwayTeam == a)
                         & (current.Date == row.Data.normalize())]
        st.markdown('**Ten mecz**')
        if len(actual) == 1:
            m = actual.iloc[0]
            details = [('Gole', 'FTHG', 'FTAG'), ('Strzały', 'HS', 'AS'), ('Celne strzały', 'HST', 'AST'),
                       ('Rzuty rożne', 'HC', 'AC'), ('Żółte kartki', 'HY', 'AY'),
                       ('Czerwone kartki', 'HR', 'AR'), ('Faule', 'HF', 'AF')]
            render_stats_comparison(h, a, ((label, m[x], m[y]) for label, x, y in details), decimals=0)
        else:
            st.caption('Brak jednoznacznie dopasowanych statystyk spotkania.')

    st.markdown('**Porównanie drużyn**')
    st.caption('Średnie z bieżącego sezonu, przed datą spotkania.')
    comparison(before, h, a)
    mode = st.radio('Ostatnie mecze przed spotkaniem',
                    ['Ogółem', 'Gospodarz u siebie / Gość na wyjeździe'],
                    horizontal=True, key=f'recent_{key}')
    for col, club, venue in zip(st.columns(2), [h, a], ['Dom', 'Wyjazd']):
        with col:
            st.markdown(f'**{escape(club)}**')
            render_recent(before, club, venue if mode != 'Ogółem' else mode)

    with st.expander('Rozkłady historyczne'):
        render_history_charts(before, h, a, f'history_{key}')
    with st.expander('Średnie ważone: dom i wyjazd'):
        st.caption('Maksymalnie 10 zakończonych meczów w każdej roli, przed spotkaniem.')
        for club, col in zip([h, a], st.columns(2)):
            with col:
                st.markdown(f'**{escape(club)}**')
                club_statistics(before, club, tau)
    if row.Status == 'FINISHED':
        with st.expander('Wynik na tle modelu ligi'):
            render_score_review(before, row)


def render_match(row, current, history, standings, tau, code, snapshot=None, forecasts=None):
    h, a = row.Gospodarz, row.Gość
    # Przy rozegranych meczach forma jest liczona przed ich datą, bez późniejszych wyników.
    before = current[current.Date < row.Data.normalize()]
    h_html, a_html = escape(h), escape(a)
    if forecasts is None:
        forecasts = match_forecasts(history, h, a, row.Data, tau)
    probabilities = matrix = None
    exact_score = card_btts = ''
    final_label = '<small>Wynik końcowy</small>' if row.Status == 'FINISHED' else ''
    score = f'<div class="score">{escape(row.Wynik)}{final_label}</div>'
    if row.Status in ('SCHEDULED', 'TIMED') and row.Wynik == '—' and forecasts['Gole']:
        rates = forecasts['Gole'][:2]
        matrix = score_matrix(*rates)
        gh, ga, probability = leading_scores(matrix)[0]
        probabilities = goal_outcomes(matrix)
        card_btts = (f'<div class="card-btts"><span>{BTTS_LABEL}</span>'
                     f'<b>{btts_chance(matrix)} szans</b></div>')
        chance = f'{probability:.1%}'.replace('.', ',')
        score = '<span aria-hidden="true">–</span>'
        exact_score = ('<div class="exact-score"><span>Najczęstszy dokładny wynik</span>'
                       f'<span class="exact-score-value"><b>{gh}:{ga}</b><small>{chance} szans</small></span></div>')
    elif row.Status in ('SCHEDULED', 'TIMED') and row.Wynik == '—':
        score = '<div class="score">—<small>Brak prognozy</small></div>'
    status = {'FINISHED':'Zakończony', 'TIMED':'Zaplanowany', 'SCHEDULED':'Zaplanowany',
              'POSTPONED':'Przełożony', 'IN_PLAY':'W trakcie', 'PAUSED':'Przerwa',
              'SUSPENDED':'Wstrzymany', 'CANCELLED':'Odwołany', 'AWARDED':'Walkower'}.get(row.Status, row.Status or '—')
    identity = int(row.FixtureID) if pd.notna(row.FixtureID) else (h, a, row.Data.isoformat())
    card = st.empty()
    if row.Status in ('SCHEDULED', 'TIMED') and forecasts['Gole'] is None:
        if row.Unmapped:
            st.caption('Sprawdź mapowanie nazw drużyn: ' + ', '.join(row.Unmapped))
        else:
            st.caption('Za mało wcześniejszych wyników ligi lub meczów drużyn w odpowiedniej roli.')
    with st.expander('Prognozy i szczegóły · Gole · Rożne · Kartki'):
        forecast, statistics, ctx, h2h = st.tabs(['Prognozy', 'Statystyki', 'Kontekst', 'H2H'])
        with forecast:
            if row.Status == 'FINISHED':
                render_observation(row, current, code)
                st.caption('Poniższe prognozy odtworzono obecną wersją modelu.')
            forecast_panel = st.container()
            if row.Status in ('SCHEDULED', 'TIMED') and row.Wynik == '—':
                render_match_summary(forecasts, before, h, a)
            prices = render_market_odds(row, forecasts, snapshot)
            with forecast_panel:
                render_match_forecast(forecasts, h, a, row.Data, market_visible=bool(prices), fixture_id=row.FixtureID,
                                      card_visible=probabilities is not None, league_results=current, goal_matrix=matrix)
            compact_odds = ''
            if probabilities is not None or prices:
                fields = []
                percentages = [round(p * 100) for p in probabilities] if probabilities is not None else []
                for i, name in enumerate(('Gospodarze', 'Remis', 'Goście')):
                    chance = f'<strong>{percentages[i]}%</strong>' if percentages else ''
                    price = ('<small>Kurs ' + f'{prices[i]:.2f}'.replace('.', ',') + '</small>') if prices else ''
                    leader = ' class="leading-outcome"' if percentages and percentages[i] == max(percentages) and percentages.count(percentages[i]) == 1 else ''
                    fields.append(f'<span{leader}><small>{name}</small>{chance}{price}</span>')
                caption = '<small class="card-chances-label">Szanse modelu</small>' if probabilities is not None else ''
                compact_odds = caption + '<div class="card-odds" role="group" aria-label="Szanse i kursy">' + ''.join(fields) + '</div>'
            card.markdown(f'<div class="match-card"><div class="match-line">'
                        f'<div class="club">{crest(row.HomeID)}{h_html}</div>'
                        f'{score}'
                        f'<div class="club">{a_html}{crest(row.AwayID)}</div></div>'
                        f'<div class="match-meta">{warsaw_time(row.Data):%d.%m.%Y %H:%M %Z} · {escape(status)}</div>'
                        f'{compact_odds}{exact_score}{card_btts}<div class="form-row"><span>{form_badges(form(before,h))}</span><span>{form_badges(form(before,a))}</span></div></div>',
                        unsafe_allow_html=True)
        with statistics:
            render_match_statistics(row, current, before, tau, f'{code}_{identity}')
        with ctx:
            if not row.Unmapped:
                render_match_context_signals(match_context_signals(current, h, a, row.Data))
            st.markdown('**Tabela przed meczem**')
            compact_standings(table(before, standings.Drużyna.tolist()), [h, a])
            for col, club in zip(st.columns(2), [h,a]):
                with col:
                    st.markdown(f'**{escape(club)}**')
                    items = ''.join(f'<li>{escape(line)}</li>' for line in narrative(before, club))
                    st.markdown(f'<ul class="context-lines">{items}</ul>', unsafe_allow_html=True)
        with h2h:
            past = meetings(history[history.Date < row.Data.normalize()], h, a).head(5)
            if past.empty:
                st.caption('Brak wcześniejszych spotkań w dostępnych danych ligowych.')
            else:
                meeting_results(past)


def warsaw_time(utc_time):
    return pd.to_datetime(utc_time, utc=True).tz_convert('Europe/Warsaw')


def match_day_heading(day, today):
    weekdays = ('poniedziałek', 'wtorek', 'środa', 'czwartek', 'piątek', 'sobota', 'niedziela')
    weekday = weekdays[day.weekday()]
    date_text = day.strftime('%d.%m' if day.year == today.year else '%d.%m.%Y')
    if day == today:
        return f'Dzisiaj · {weekday}, {date_text}'
    return f'{weekday.capitalize()} · {date_text}'


def default_round(schedule, now):
    dated = schedule.dropna(subset=['Kolejka', 'Data']).sort_values('Data')
    upcoming = dated[(dated.Data >= now) & dated.Status.isin(['SCHEDULED', 'TIMED'])]
    if not upcoming.empty:
        return upcoming.iloc[0].Kolejka
    live = dated[(dated.Data >= now - pd.Timedelta(hours=3)) & (dated.Data <= now)
                 & dated.Status.isin(['IN_PLAY', 'PAUSED'])]
    if not live.empty:
        return live.iloc[-1].Kolejka
    finished = dated[(dated.Data <= now) & (dated.Status == 'FINISHED')]
    return finished.iloc[-1].Kolejka if not finished.empty else schedule.Kolejka.max()


ROUND_THRESHOLDS = {
    f'{label} · {over_line(threshold)}': (label, threshold)
    for label, threshold in DEFAULT_EVENT_THRESHOLDS.items()
}
ROUND_THRESHOLDS[BTTS_LABEL] = ('Gole', None)


def threshold_probability(label, estimate, threshold):
    if estimate is None:
        return None
    if label == 'Gole':
        matrix = score_matrix(*estimate[:2])
        if threshold is None:
            return btts_probability(matrix)
        distribution = goal_total_distribution(matrix)
    else:
        distribution = forecast_count_model(label, estimate)
    return float(distribution.sf(threshold - 1))


def render_round_review(games, forecasts, key):
    with st.expander('Przegląd kolejki', expanded=False):
        st.caption('Nadchodzące mecze kolejki · szanse według modelu.')
        if games.empty:
            st.caption('Brak nadchodzących zaplanowanych meczów w tej kolejce.')
            return
        choice = st.selectbox('Zdarzenie', list(ROUND_THRESHOLDS), key=key)
        label, threshold = ROUND_THRESHOLDS[choice]
        ranked = [(row, threshold_probability(label, forecasts[row.Index][label], threshold))
                  for row in games.itertuples()]
        # Keep kickoff order for equal probabilities and put missing forecasts last.
        ranked.sort(key=lambda entry: (entry[1] is None, -(entry[1] or 0)))
        rows = []
        for row, chance in ranked:
            value = f'{chance:.1%}'.replace('.', ',') if chance is not None else 'Brak danych'
            pair = ''.join(
                f'<span class="round-review-team"><span>{crest(team_id)}</span><span>{escape(name)}</span></span>'
                for name, team_id in ((row.Gospodarz, row.HomeID), (row.Gość, row.AwayID))
            )
            rows.append(f'<tr><td><span class="round-review-pair">{pair}</span></td><td>{value}</td></tr>')
        st.markdown('<table class="mobile-table round-review"><thead><tr>'
                    '<th scope="col">Mecz</th><th scope="col">Szansa</th></tr></thead><tbody>'
                    + ''.join(rows) + '</tbody></table>', unsafe_allow_html=True)


def render_round(schedule, current, history, standings, tau, code, year):
    if schedule.empty:
        st.info('Terminarz jest niedostępny. Możesz wybrać drużyny ręcznie.')
        return
    rounds = sorted(schedule.Kolejka.dropna().unique())
    if not rounds:
        st.caption('Brak kolejek.')
        return
    now = pd.Timestamp.now(tz='UTC').tz_localize(None)
    default = default_round(schedule, now)
    widget = f'round_{code}_{year}'
    preference = f'selected_{widget}'
    if st.session_state.get(preference) not in rounds:
        st.session_state.pop(preference, None)
    st.session_state[widget] = st.session_state.get(preference, default)

    def remember_round():
        st.session_state[preference] = st.session_state[widget]

    selected = st.selectbox('Kolejka', rounds, key=widget, on_change=remember_round)
    games = schedule[schedule.Kolejka == selected].sort_values('Data').reset_index(drop=True)
    upcoming = games.Status.isin(['TIMED', 'SCHEDULED']) & (games.Data > now)
    candidates = games.loc[upcoming & (games.Wynik == '—')]
    forecasts = {row.Index: match_forecasts(history, row.Gospodarz, row.Gość, row.Data, tau)
                 for row in candidates.itertuples()}
    backend = archive_backend()
    if backend is not None:
        # Keep coverage of the selected round and additionally capture nearby
        # confirmed fixtures in this already-loaded league, without rendering them.
        nearby = archive_candidates(schedule, now)
        selected_ids = set(candidates.FixtureID.dropna())
        other = nearby.loc[~nearby.FixtureID.isin(selected_ids)]
        try:
            for row in candidates.itertuples():
                archive_pending(row, forecasts[row.Index], current, code, now, backend)
            for row in other.itertuples():
                if row.Unmapped:
                    continue
                estimate = match_forecasts(history, row.Gospodarz, row.Gość, row.Data, tau)
                archive_pending(row, estimate, current, code, now, backend)
        except ForecastDatabaseError as exc:
            st.caption(str(exc))
        except (OSError, sqlite3.Error, ValueError):
            st.caption('Magazyn prognoz jest niedostępny.')
    render_round_review(candidates, forecasts, f'review_{code}_{year}_{selected}')
    snapshot = league_market(code) if upcoming.any() else None
    today = warsaw_time(now).date()
    for day, group in games.groupby(warsaw_time(pd.DatetimeIndex(games.Data)).date, sort=True):
        st.markdown(f'<div class="date-bar" role="heading" aria-level="3">{match_day_heading(day, today)}</div>', unsafe_allow_html=True)
        for row in group.itertuples():
            render_match(row, current, history, standings, tau, code, snapshot,
                         forecasts=forecasts.get(row.Index))


def attribution():
    st.markdown('<footer>Football data provided by the Football-Data.org API</footer>', unsafe_allow_html=True)


def main():
    st.set_page_config(page_title='Zipybets', page_icon='⚽', layout='wide')
    st.markdown(CSS, unsafe_allow_html=True)
    year = season_year()
    league = st.sidebar.selectbox('Liga', list(LIGI))
    code, competition, tau = LIGI[league]
    try:
        default_key = st.secrets.get('FOOTBALL_DATA_API_KEY', '')
    except Exception:
        default_key = ''
    key = default_key or os.getenv('FOOTBALL_DATA_API_KEY', '')
    current, error = load_results(code, year)
    matches, notice = load_fixtures(competition, year, key)
    _, _, _, missing = merge_fixtures(current, matches)
    if missing:
        overrides = {}
        with st.expander('Mapowanie nazw drużyn'):
            options = ['—'] + sorted(set(current.HomeTeam) | set(current.AwayTeam))
            for tid, label in missing:
                selection = st.selectbox(label, options, key=f'mapping_{code}_{year}_{tid}')
                if selection != '—':
                    overrides[tid] = selection
    else:
        overrides = {}
    current, schedule, roster, missing = merge_fixtures(current, matches, overrides)
    logo = ("https://a.espncdn.com/i/leaguelogos/soccer/500/11.png" if code == "N1"
            else f"https://crests.football-data.org/{LEAGUE_ICONS[code]}.png")
    freshness = f' · Ostatni wynik {current.Date.max():%d.%m.%Y}' if not current.empty else ''
    logo_class = ' class="premier-league-logo"' if code == 'E0' else ''
    st.markdown(f'<div class="hero"><img{logo_class} src="{logo}" alt="">'
                f'<div><strong>Zipybets · {escape(league)}</strong><small>Sezon {season_label(year)} · {len(current)} zakończonych meczów{freshness}</small></div></div>', unsafe_allow_html=True)
    render_match_calendar(key)
    if error:
        st.warning('Nie udało się pobrać bieżącego CSV. Nie zastępuję go wynikami starego sezonu.')
    if notice:
        st.info(notice)
    if missing:
        st.warning('Nazwy wymagające sprawdzenia: ' + ', '.join(label for _, label in missing) + '. Ustaw dopasowanie w sekcji mapowania.')
    if not roster or current.empty:
        st.warning('Brak wyników bieżącego sezonu. Spróbuj odświeżyć dane później.')
        attribution()
        return
    standings = table(current, roster)
    history = [current]
    for old_year in range(year - 1, year - 4, -1):
        old, err = load_results(code, old_year)
        if err:
            st.warning(f'Brak danych historycznych: {season_label(old_year)}')
        history.append(old)
    all_games = pd.concat(history, ignore_index=True)
    ids = crest_index(schedule)
    matches_tab, overview, teams, trends, h2h, model = st.tabs(['Mecze', 'Tabela', 'Drużyny', 'Tendencje', 'H2H', 'Model'])
    with trends:
        render_league_trend(current, roster, ids, code)
    with matches_tab:
        render_round(schedule, current, all_games, standings, tau, code, year)
        if (schedule.empty or schedule.Kolejka.isna().all()) and len(roster) >= 2:
            st.subheader('Prognoza dla wybranej pary')
            left, right = st.columns(2)
            home = left.selectbox('Gospodarze', roster)
            away = right.selectbox('Goście', [team for team in roster if team != home])
            kickoff = st.date_input('Data spotkania', value=date.today(), min_value=date.today())
            kickoff = pd.Timestamp(kickoff)
            forecasts = match_forecasts(all_games, home, away, kickoff, tau)
            render_match_forecast(forecasts, home, away, kickoff, league_results=current)
            signals = match_context_signals(current, home, away, kickoff)
            if signals:
                with st.expander('Kontekst wybranej pary'):
                    render_match_context_signals(signals)
    with overview:
        compact_standings(standings, ids=ids)
        with st.expander('Pełna tabela ligowa'):
            render_standings(standings, ids)
    with teams:
        team = st.selectbox('Drużyna', roster)
        st.markdown(f'<div class="match-card"><div class="club">{crest(ids.get(team))}{escape(team)}</div><div class="form-row"><span>Forma · ostatnie 5</span><span>{form_badges(form(current,team))}</span></div></div>', unsafe_allow_html=True)
        st.caption('Średnie ważone z maksymalnie 10 meczów domowych / wyjazdowych, tylko bieżący sezon.')
        club_statistics(current, team, tau)
        st.subheader('Ostatnie mecze — bieżący sezon')
        venue = st.radio('Miejsce rozegrania', ['Ogółem', 'Dom', 'Wyjazd'], horizontal=True)
        render_recent(current, team, venue)
        metric = st.selectbox('Historyczny rozkład statystyki', list(stat_values(current,team).columns))
        display_distribution(current,team,metric)
        distribution = goal_distribution(current, team, tau)
        if not distribution.empty:
            with st.expander('Rozkład goli · porównanie z Poissonem'):
                st.caption('Słupki: rozegrane mecze. Linia z punktami: opisowy model Poissona dla tego klubu.')
                chart = go.Figure()
                chart.add_bar(x=distribution.index, y=distribution['Zaobserwowane'], name='Rozegrane mecze',
                              marker_color='#52887c')
                chart.add_scatter(x=distribution.index, y=distribution['Model Poissona'], name='Model Poissona',
                                  mode='lines+markers', line=dict(color='#a26935', width=3), marker_size=7)
                chart.update_layout(height=260, showlegend=False, margin=dict(l=0, r=10, b=0, t=10),
                                    xaxis=dict(title='Gole zdobyte', type='category', tickangle=0, automargin=True),
                                    yaxis=dict(title='Odsetek meczów [%]', rangemode='tozero', automargin=True))
                st.plotly_chart(chart, use_container_width=True, config={'displayModeBar': False},
                                key='team_goal_history')
    with h2h:
        left, right = st.columns(2)
        a = left.selectbox('Pierwszy klub', roster, key='h2h_a')
        others = [t for t in roster if t != a]
        if others:
            b = right.selectbox('Drugi klub', others, key='h2h_b')
            past = meetings(all_games, a, b)
            meeting_results(past)
            if not past.empty:
                with st.expander('Szczegółowe statystyki spotkań'):
                    st.dataframe(past[COLS[:9]], hide_index=True, use_container_width=True)
    with model:
        st.subheader('Jak czytać prognozy')
        st.write('Szansa wygranej obejmuje wszystkie zwycięskie wyniki. Najczęstszy dokładny wynik opisuje jedną parę liczb goli. Dlatego remis 1:1 może być najczęstszym wynikiem, gdy jedna drużyna jest faworytem 1X2.')
        st.write('Suwak pokazuje szansę na co najmniej wybraną liczbę zdarzeń. Oczekiwana liczba jest średnią rozkładu. Historia opisuje rozegrane mecze, a prognoza dotyczy wskazanego spotkania.')
        st.subheader('Historyczne wyniki całej ligi')
        st.caption('Dopasowanie Poissona z korektą Dixon-Colesa do zakończonych spotkań bieżącego sezonu. Nie prognozuje konkretnego meczu.')
        result = historical_score_profile(current)
        if result:
            matrix, actual, count = result
            st.write(f'Próba: {count} meczów. Macierz modelowa (%), wiersze: gole gospodarzy, kolumny: gole gości. Zakres 0–6, normalizacja w obrębie zakresu.')
            ceiling = matrix.to_numpy().max()
            rows = []
            for idx, row in matrix.iterrows():
                cells = ''.join(f'<td style="background:rgba(53,174,128,{min(.7,v/ceiling*.7):.2f})">{v:.1f}%</td>' for v in row)
                rows.append(f'<tr><th>{idx}</th>{cells}</tr>')
            st.markdown('<div class="table-wrap"><table class="league-table"><thead><tr><th></th>' + ''.join(f'<th>{i}</th>' for i in matrix.columns) + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>', unsafe_allow_html=True)
            common = actual.sort_values(ascending=False).head(10)
            st.bar_chart(pd.DataFrame({'Częstość rzeczywista (%)':common.values*100},index=[f'{int(h)}:{int(a)}' for h,a in common.index]))

    attribution()


if __name__ == '__main__':
    main()
