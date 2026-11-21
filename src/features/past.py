"""Labelled training rows from finished seasons, built by the current-season code."""

from __future__ import annotations

import pandas as pd

from src.data.past_seasons import PastSeason
from src.features.build_features import KEY, SNAPSHOT_COLUMNS, assemble_features
from src.features.context import build_feature_history, build_team_results


def build_past_features(
    name: str, season: PastSeason, windows: list[int], stats: list[str], target: str, before: pd.Timestamp,
    per90_stats: list[str] | None = None, season_to_date: bool = False, team_form: bool = False,
) -> pd.DataFrame | None:
    """Return one season's rows in the current feature schema, or None.

    Reusing assemble_features keeps every input past-only within its own
    season and identical in meaning to this season's. Pre-deadline snapshots
    were never archived, so those columns stay unknown. A season recorded
    before a configured statistic existed cannot supply it and is skipped.
    """
    if season.fixtures.kickoff_time.max() >= before:
        raise ValueError(f"Past season {name} must finish before the current season starts.")
    needed = dict.fromkeys([target, "minutes", "starts", *stats, *(per90_stats or [])])
    if any(column not in season.stats.columns for column in needed):
        return None
    # A player who changes club inside one gameweek has no single club context.
    clubs = season.spine.groupby(KEY).own_team_id.transform("nunique")
    history = build_feature_history(season.stats, season.spine[clubs == 1], season.fixtures)
    results = build_team_results(season.fixtures, season.spine, season.fixture_stats)
    features, _, _ = assemble_features(
        history, season.players, season.fixtures, results, pd.DataFrame(columns=[*KEY, *SNAPSHOT_COLUMNS]),
        windows, stats, target, None, per90_stats=per90_stats, season_to_date=season_to_date, team_form=team_form,
    )
    features.insert(0, "season", name)
    return features
