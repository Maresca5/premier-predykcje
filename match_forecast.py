"""Pregame count forecasts from league and venue-specific match history."""
import numpy as np
from scipy.stats import poisson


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


def forecast_goals(history, home, away, kickoff, tau):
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
        raw_rate = attacking_rate * mean(defence, goals) / league_rate * form_factor(team)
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
