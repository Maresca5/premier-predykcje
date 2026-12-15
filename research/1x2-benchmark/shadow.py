"""Private, forward-only Zipybets forecasts and read-only scoring."""
import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

import benchmark

APP_SHA256 = "917b985cf06d7b0ee88e607770f8931c19bb31b5d67a646d3baafb2d3a8e802a"
SCHEMA = "zipybets-shadow-1x2-v1"
MODELS = ("liga", "zipybets", "bez_formy", "poisson_ridge")
OUTCOMES = ("home", "draw", "away")


def utc_now():
    return datetime.now(timezone.utc)


def utc(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z", value):
        raise ValueError("expected an explicit UTC timestamp, e.g. 2026-12-19T15:00:00Z")
    return datetime.fromisoformat(value[:-1]+"+00:00")


def stamp(value):
    return value.isoformat().replace("+00:00", "Z")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate_source(value):
    parts = urlparse(value)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("source must be a public HTTPS URL without user info, query or fragment")


def validate_fixture(item, now):
    if not isinstance(item, dict):
        raise ValueError("fixture must be a JSON object")
    required = ("id", "league", "home", "away", "kickoff_utc", "observed_utc", "source", "status")
    if not all(isinstance(item.get(k), str) and item[k] and item[k] == item[k].strip() for k in required):
        raise ValueError("missing or invalid fixture metadata")
    if not re.fullmatch(r"[a-z0-9._-]{2,36}:[A-Za-z0-9._-]{1,48}", item["id"]):
        raise ValueError("use a stable namespaced fixture ID, e.g. premierleague:2645352")
    if item["home"] == item["away"] or item["status"] != "scheduled":
        raise ValueError("need a distinct-team scheduled fixture")
    validate_source(item["source"])
    kickoff, observed = utc(item["kickoff_utc"]), utc(item["observed_utc"])
    if not (observed <= now < kickoff) or now-observed > timedelta(hours=24):
        raise ValueError("fixture must be freshly verified and strictly pre-kickoff")
    return {k: item[k] for k in required}


def forecast(item, scope, past, as_of, tau):
    kickoff = utc(item["kickoff_utc"])
    day = min(pd.Timestamp(kickoff.date()), pd.Timestamp(as_of.date()))
    # CSVs contain dates, not trustworthy publication timestamps. Exclude all
    # games dated on/after the UTC capture date AND the UTC kickoff date.
    past = past[past.Date < day]
    if past.empty or not (past.Date < day).all():
        raise ValueError("no eligible past results")
    teams = sorted(set(past.HomeTeam) | set(past.AwayTeam))
    home, away = item["home"], item["away"]
    if home not in teams or away not in teams:
        raise ValueError("teams must match Football-Data CSV names exactly")
    # Day of scheduled kickoff is the inference date. Only past above is visible.
    predict_day = pd.Timestamp(kickoff.date())
    prod = scope["forecast_goals"](past, home, away, predict_day, tau)
    if prod is None:
        raise ValueError("current Zipybets has insufficient venue history; not a matched comparison")
    no_form = scope["forecast_goals"](past, home, away, predict_day, tau, use_form=False)
    ridge = benchmark.fit_ridge(past, predict_day, teams)(home, away)
    rates = dict(zip(MODELS, (prod[4:6], prod[:2], no_form[:2], ridge)))
    return {name: {"rates": list(map(float, r)),
                   "probabilities": dict(zip(OUTCOMES, map(float, scope["goal_outcomes"](scope["score_matrix"](*r)))))}
            for name,r in rates.items()}, len(past), str(past.Date.max().date())


def capture_one(item, scope, source_hash, args, started):
    league = {props[0]: props[-1] for props in scope["LIGI"].values()}
    if item["league"] not in league:
        raise ValueError(f"{item['league']}: unknown league")
    kickoff = utc(item["kickoff_utc"])
    season = kickoff.year if kickoff.month >= 7 else kickoff.year-1
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(benchmark.load_csv, [
            (item["league"], year, args, scope["clean_results"]) for year in range(season-3, season+1)
        ]))
    history = pd.concat([frame for _, _, frame, _ in rows], ignore_index=True)
    probs, past_n, through = forecast(item, scope, history, started, league[item["league"]])
    complete = utc_now()
    validate_fixture(item, complete)
    if started.date() != complete.date():
        raise ValueError("UTC date changed during computation; capture again")
    return {"schema": SCHEMA, "captured_utc": stamp(complete), "fixture": item,
            "app_sha256": source_hash, "benchmark_sha256": sha(Path(benchmark.__file__).read_bytes()),
            "capture_code_sha256": sha(Path(__file__).read_bytes()),
            "config": {"decay_days": benchmark.TAU_DAYS, "ridge": benchmark.RIDGE, "rho": -.13,
                       "history_seasons": 3, "app_tau_days": league[item["league"]]},
            "eligible_results": past_n, "history_through": through,
            "sources": {str(season): manifest for _, season, _, manifest in rows}, "models": probs}


def write_once(path, record, not_after=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, pending = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            os.fchmod(file.fileno(), 0o400)
        if not_after is not None and utc_now() >= not_after:
            raise ValueError("kickoff reached before writing the capture")
        os.link(pending, path)  # Atomic, exclusive create; no overwrite.
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        os.unlink(pending)


def score(record, result, now):
    item = record["fixture"]
    if (record.get("schema") != SCHEMA or result.get("status") != "finished"
            or any(item[k] != result.get(k) for k in ("id", "league", "kickoff_utc", "home", "away"))):
        raise ValueError("need same fixture ID, league, whole-team identity and kickoff, with final result")
    validate_source(result["source"])
    if not utc(item["observed_utc"]) <= utc(record["captured_utc"]) < utc(item["kickoff_utc"]) < utc(result["observed_utc"]) <= now:
        raise ValueError("result must have been observed after kickoff; capture must be pre-kickoff")
    goals = [result.get(k) for k in ("home_goals", "away_goals")]
    if not all(type(g) is int and g >= 0 for g in goals):
        raise ValueError("need non-negative integer final goals")
    outcome = OUTCOMES[(goals[1] > goals[0]) - (goals[0] > goals[1]) + 1]
    metrics = {}
    if set(record["models"]) != set(MODELS):
        raise ValueError("unexpected models in capture")
    for name in MODELS:
        p = record["models"][name]["probabilities"]
        if set(p) != set(OUTCOMES) or not all(isinstance(v,(int,float)) and 0<v<1 for v in p.values()) or not math.isclose(sum(p.values()), 1, abs_tol=1e-8):
            raise ValueError("invalid probabilities")
        metrics[name] = {"log_loss": -math.log(p[outcome]), "brier": sum((v-float(k == outcome))**2 for k,v in p.items())}
    return {"id": item["id"], "actual_1x2": outcome, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    capture = subs.add_parser("capture")
    capture.add_argument("--fixtures", type=Path, required=True)
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--app", type=Path, required=True)
    capture.add_argument("--data", type=Path, default=Path("data"))
    capture.add_argument("--download", action="store_true")
    replay = subs.add_parser("score")
    replay.add_argument("--snapshot", type=Path, required=True)
    replay.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "score":
        print(json.dumps(score(json.loads(args.snapshot.read_text()), json.loads(args.result.read_text()), utc_now()),
                         ensure_ascii=False, indent=2))
        return
    source = args.app.read_bytes()
    source_hash = sha(source)
    if source_hash != APP_SHA256:
        parser.error("app.py must come from the frozen benchmark commit 1c6dba0")
    scope = benchmark.load_app(source)
    items = json.loads(args.fixtures.read_text())
    if not isinstance(items, list) or not items:
        parser.error("supply a nonempty JSON fixture list")
    items = [validate_fixture(item, utc_now()) for item in items]
    if len(set(item["id"] for item in items)) != len(items):
        parser.error("duplicate fixture IDs in capture batch")
    for item in items:
        path = args.out / (item["id"].replace(":", "--") + "-" + sha(item["id"].encode())[:12] + ".json")
        if path.exists():
            print(f"preserved {path}")
            continue
        started = utc_now()
        validate_fixture(item, started)
        record = capture_one(item, scope, source_hash, args, started)
        if utc_now() >= utc(item["kickoff_utc"]):
            raise ValueError("kickoff reached before writing the capture")
        try:
            write_once(path, record, not_after=utc(item["kickoff_utc"]))
        except FileExistsError:
            print(f"preserved {path}")
        else:
            print(f"captured {path}")


if __name__ == "__main__":
    main()
