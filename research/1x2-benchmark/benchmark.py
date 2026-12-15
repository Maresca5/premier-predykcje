"""Private rolling 1X2 evaluation. No Streamlit runtime or services required.

Run beside app.py (or pass --app). Evaluates repository model functions from the
exact supplied source via AST, without importing app startup. By default uses
locally downloaded raw provider CSVs. --download uses the official archive only.
"""
import argparse
import ast
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

# Prespecified candidate: exp(-age/240), L2 penalty 3, 3 prior seasons.
# Keep the application's DC score matrix fixed to isolate differences in rates.
TAU_DAYS = 240.0
RIDGE = 3.0
SOURCE = "https://www.football-data.co.uk/mmz4281/"
SOURCE_NAMES = {"clean_results", "forecast_goals", "score_matrix", "goal_outcomes"}
MODEL_NAMES = ("liga", "zipybets", "bez_formy", "poisson_ridge")


def load_app(source):
    tree = ast.parse(source)
    model = ast.Module(body=[
        elem for elem in tree.body
        if (isinstance(elem, ast.FunctionDef) and elem.name in SOURCE_NAMES)
        or (isinstance(elem, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in {"LIGI", "COLS"} for t in elem.targets))
    ], type_ignores=[])
    scope = dict(np=np, pd=pd, poisson=poisson)
    exec(compile(model, "app.py#model", "exec"), scope)
    return scope


def load_csv(job):
    code, season, args, cleaner = job
    folder = f"{season % 100:02}{(season + 1) % 100:02}"
    url = f"{SOURCE}{folder}/{code}.csv"
    if args.download:
        with urlopen(url, timeout=30) as f:
            raw = f.read()
    else:
        raw = (args.data / f"{folder}-{code}.csv").read_bytes()
    frame = pd.read_csv(io.BytesIO(raw), encoding_errors="replace")
    odds = ["AvgCH", "AvgCD", "AvgCA"]
    extra = frame.reindex(columns=["Date", "HomeTeam", "AwayTeam", *odds]).copy()
    extra.Date = pd.to_datetime(extra.Date, dayfirst=True, errors="coerce")
    extra = extra.drop_duplicates(["Date", "HomeTeam", "AwayTeam"])
    clean = cleaner(frame, season).merge(extra, on=["Date", "HomeTeam", "AwayTeam"], validate="1:1")
    if len(clean) < 30:
        raise ValueError(f"{code}/{season}: only {len(clean)} rows")
    return code, season, clean, dict(source=url, sha256=hashlib.sha256(raw).hexdigest(),
                                    rows=len(clean), through=str(clean.Date.max().date()))


def fit_ridge(past, day, teams):
    team_ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    h = past.HomeTeam.map(team_ix).to_numpy(int)
    a = past.AwayTeam.map(team_ix).to_numpy(int)
    gh, ga = past.FTHG.to_numpy(), past.FTAG.to_numpy()
    weights = np.exp(-(day - past.Date).dt.days.to_numpy() / TAU_DAYS)

    def loss_grad(x):
        att, defence = x[2:n+2], x[n+2:]
        lh, la = x[0]+att[h]+defence[a], x[1]+att[a]+defence[h]
        mh, ma = np.exp(lh), np.exp(la)
        dh, da = weights*(mh-gh), weights*(ma-ga)
        val = weights @ (mh + ma - gh*lh - ga*la) + 0.5*RIDGE*(x[2:] @ x[2:])
        grad = np.r_[dh.sum(), da.sum(),
                     np.bincount(h, dh, n)+np.bincount(a, da, n),
                     np.bincount(a, dh, n)+np.bincount(h, da, n)]
        grad[2:] += RIDGE*x[2:]
        return val, grad

    init = np.r_[np.log([np.average(gh, weights=weights), np.average(ga, weights=weights)]), np.zeros(2*n)]
    fit = minimize(loss_grad, init, method="L-BFGS-B", jac=True, options=dict(maxiter=120, ftol=1e-10))
    if not fit.success:
        raise RuntimeError(f"{day.date()}: {fit.message}")
    x = fit.x
    def predict(home, away):
        # Clubs without domestic top-flight history stay at the league prior.
        hi, ai = team_ix.get(home), team_ix.get(away)
        def effect(index, defence=False):
            return 0 if index is None else x[2+index+(n if defence else 0)]
        return np.clip(np.exp([x[0]+effect(hi)+effect(ai, True),
                                x[1]+effect(ai)+effect(hi, True)]), .3, 4.5)
    return predict


def evaluate(current, history, previous, tau, scope):
    previous_teams = set(previous.HomeTeam) | set(previous.AwayTeam)
    season = int(current.season.iloc[0])
    rows = []
    outcomes = scope["goal_outcomes"]
    score_matrix = scope["score_matrix"]
    def probs(rates):
        return np.array(outcomes(score_matrix(*rates)), dtype=float)
    for day, fixtures in current.groupby("Date", sort=True):
        past = history[(history.Date < day) & (history.season >= season-3)]
        if len(past) < 20:
            continue
        teams = sorted(set(past.HomeTeam) | set(past.AwayTeam))
        predict = fit_ridge(past, day, teams)
        for match in fixtures.itertuples(index=False):
            home, away = match.HomeTeam, match.AwayTeam
            base = scope["forecast_goals"](past, home, away, day, tau)
            if base is None:
                continue  # Common-match comparison
            noform = scope["forecast_goals"](past, home, away, day, tau, use_form=False)
            ordered = {"liga": probs(base[4:6]), "zipybets": probs(base[:2]),
                       "bez_formy": probs(noform[:2]), "poisson_ridge": probs(predict(home, away))}
            odds = np.asarray([match.AvgCH, match.AvgCD, match.AvgCA], dtype=float)
            if (np.isfinite(odds) & (odds > 1)).all():
                inv = 1 / odds
                ordered["rynek"] = inv / inv.sum()
            outcome = 1 + int(np.sign(match.FTAG - match.FTHG))
            truth = np.eye(3)[outcome]
            row = dict(day=str(day.date()), season=season, home=home, away=away,
                       promoted=home not in previous_teams or away not in previous_teams, outcome=outcome)
            for name, p in ordered.items():
                assert abs(float(p.sum())-1) < 1e-7
                row.update({f"{name}_loss": -np.log(p[outcome]), f"{name}_brier": np.sum((p-truth)**2),
                            f"{name}_fav": float(max(p)), f"{name}_fav_hit": int(p.argmax() == outcome)})
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap(df, model):
    d = (df[f"{model}_loss"] - df["zipybets_loss"]).rename("diff")
    blocks = d.groupby(pd.to_datetime(df.day).dt.strftime("%Y-%m")).agg(["sum", "count"])
    if len(blocks) < 5:
        return None
    r = np.random.default_rng(20261215)
    idx = r.integers(len(blocks), size=(5000, len(blocks)))
    result = blocks["sum"].to_numpy()[idx].sum(axis=1)/blocks["count"].to_numpy()[idx].sum(axis=1)
    return np.quantile(result, [.025,.975]).tolist()


def summarize(df, names):
    data = {"n": len(df)}
    if df.empty:
        return data
    for name in names:
        fav = df[df[f"{name}_fav"] >= .70]
        data[name] = dict(log_loss=float(df[f"{name}_loss"].mean()), brier=float(df[f"{name}_brier"].mean()),
                          favorites70=dict(n=len(fav), average=float(fav[f"{name}_fav"].mean()) if len(fav) else None,
                                            observed=float(fav[f"{name}_fav_hit"].mean()) if len(fav) else None),
                          delta_vs_zipybets_95pct_month_bootstrap=bootstrap(df, name) if name != "zipybets" else None)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=Path("app.py"))
    parser.add_argument("--leagues", nargs="+", default=["E0"])
    parser.add_argument("--seasons", nargs="+", type=int, default=[2025, 2026])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    source = args.app.read_bytes()
    scope = load_app(source)
    league_cfg = {props[0]: (name, props[-1]) for name, props in scope["LIGI"].items()}
    assert set(args.leagues).issubset(league_cfg), "Unknown league"
    jobs = [(code, year, args, scope["clean_results"]) for code in args.leagues
            for year in range(min(args.seasons)-3, max(args.seasons)+1)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        raw = {(code, year): (df, manifest) for code, year, df, manifest in pool.map(load_csv, jobs)}
    summaries, all_results, manifests = {}, [], {}
    for code in args.leagues:
        name, tau = league_cfg[code]
        cuts = []
        history = pd.concat([df.assign(season=year) for (c,year), (df, _) in raw.items() if c == code], ignore_index=True)
        for year in args.seasons:
            current = history[history.season == year]
            evaluated = evaluate(current, history, raw[code, year-1][0], tau, scope)
            evaluated["league"] = code
            cuts.append(evaluated)
            if evaluated.empty:
                raise RuntimeError(f"{code}/{year} no common fixtures")
            summaries[f"{code}-{year}"] = dict(league=name, total=len(current), model=summarize(evaluated, MODEL_NAMES),
                                               promoted=summarize(evaluated[evaluated.promoted], MODEL_NAMES))
        manifests[code] = {str(year): entry for (c,year), (_,entry) in raw.items() if c == code}
        all_results.extend(cuts)
    combined = pd.concat(all_results, ignore_index=True)
    priced = combined.dropna(subset=["rynek_loss"]) if "rynek_loss" in combined else combined.iloc[:0]
    print(json.dumps({"input_sha256": hashlib.sha256(source).hexdigest(), "files": manifests,
                      "candidate": {"tau_days": TAU_DAYS, "ridge": RIDGE, "rho": -0.13},
                      "all": summarize(combined, MODEL_NAMES),
                      "by_season": {str(k): summarize(d, MODEL_NAMES) for k,d in combined.groupby("season")},
                      "priced_matched": summarize(priced, (*MODEL_NAMES,"rynek")) if len(priced) else None,
                      "promoted": summarize(combined[combined.promoted], MODEL_NAMES), "strata": summaries},
                     allow_nan=False, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
