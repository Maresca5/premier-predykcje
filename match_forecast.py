"""Pregame count forecasts from league and venue-specific match history."""
import numpy as np
from scipy.stats import poisson, skellam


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
    )


def goal_outcomes(home_rate, away_rate):
    if home_rate == 0:
        draw = poisson.pmf(0, away_rate)
        return 0.0, draw, 1 - draw
    if away_rate == 0:
        draw = poisson.pmf(0, home_rate)
        return 1 - draw, draw, 0.0
    return (
        skellam.sf(0, home_rate, away_rate),
        skellam.pmf(0, home_rate, away_rate),
        skellam.cdf(-1, home_rate, away_rate),
    )


def leading_scores(home_rate, away_rate):
    """Return up to three exact scores, ordered by joint probability."""
    home_scores = np.arange(max(3, int(home_rate) + 3))
    away_scores = np.arange(max(3, int(away_rate) + 3))
    matrix = np.outer(poisson.pmf(home_scores, home_rate), poisson.pmf(away_scores, away_rate))
    order = np.argsort(-matrix, axis=None, kind='stable')[:3]
    scores = (np.unravel_index(index, matrix.shape) for index in order)
    return [(int(h), int(a), matrix[h, a]) for h, a in scores if matrix[h, a] > 0]
