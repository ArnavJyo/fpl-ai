"""Last season's totals as a per-player prior, known before gameweek 1."""

from __future__ import annotations

from typing import Any

import pandas as pd

# Fewer minutes than three full matches is too little to quote as a rate.
MIN_PRIOR_MINUTES = 270
SEASON_GAMEWEEKS = 38
RATES = {
    "prior_points_per90": "total_points",
    "prior_xgi_per90": "expected_goal_involvements",
    "prior_xgc_per90": "expected_goals_conceded",
    "prior_defcon_per90": "defensive_contribution",
}
PRIOR_COLUMNS = ["prior_season_known", "prior_minutes", "prior_points_per_gameweek", *RATES]


def build_prior_season(summaries: dict[int, dict[str, Any]]) -> pd.DataFrame:
    """One row per player from the immediately preceding season's totals.

    Rolling form is empty in the opening weeks and for new signings from other
    Premier League clubs; this fills that gap. The preceding season is the most
    recent one any player has. Older seasons are ignored rather than treated
    as current evidence, and absent players keep unknown rates.
    """
    seasons = [past["season_name"] for summary in summaries.values() for past in summary.get("history_past", [])]
    latest = max(seasons) if seasons else None
    rows = []
    for element_id, summary in summaries.items():
        past = next((entry for entry in summary.get("history_past", []) if entry["season_name"] == latest), None)
        minutes = int(past["minutes"]) if past else 0
        row = {
            "element_id": element_id, "prior_season_known": float(past is not None), "prior_minutes": float(minutes),
            "prior_points_per_gameweek": past["total_points"] / SEASON_GAMEWEEKS if past else float("nan"),
        }
        for column, source in RATES.items():
            enough = past is not None and minutes >= MIN_PRIOR_MINUTES
            row[column] = float(past[source]) / minutes * 90 if enough else float("nan")
        rows.append(row)
    return pd.DataFrame(rows, columns=["element_id", *PRIOR_COLUMNS])
