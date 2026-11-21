"""Build past-only rolling averages: python -m src.features.build_rolling."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from pandas.api.types import is_integer_dtype, is_numeric_dtype

from src.common import load_config, read_table, write_table

KEY = ["element_id", "gameweek"]
# Below this, a per-90 rate extrapolates a cameo into a full match.
MIN_PER90_MINUTES = 60


def build_rolling_features(
    history: pd.DataFrame,
    windows: Sequence[int],
    stats: Sequence[str],
    target: str = "total_points",
    per90_stats: Sequence[str] = (),
    season_to_date: bool = False,
) -> pd.DataFrame:
    """Return target-week rows with averages from strictly earlier gameweeks.

    Windows span calendar gameweeks, including weeks with missing records.
    Missing records are unknown, not zero. Counts describe the available
    records in each window; players without history have missing averages.
    The target is a label, never an input to the model for that same week.

    season_to_date adds a "season" window over every earlier gameweek.
    per90_stats adds minute-weighted rates (window total / window minutes),
    which separate "played little" from "played badly"; they are unknown
    until the window holds MIN_PER90_MINUTES.
    """
    if not windows or any(type(window) is not int or window < 1 for window in windows):
        raise ValueError("Rolling windows must be positive integers.")
    if len(set(windows)) != len(windows):
        raise ValueError("Rolling windows must be unique.")
    if not stats or len(set(stats)) != len(stats) or set(stats) & set(KEY):
        raise ValueError("Rolling stats must be unique and must not include the row keys.")
    if target in KEY:
        raise ValueError("The target must not be a row key.")
    if len(set(per90_stats)) != len(per90_stats) or set(per90_stats) & {*KEY, "minutes"}:
        raise ValueError("Per-90 stats must be unique and must not include minutes or the row keys.")
    summed = list(dict.fromkeys([*per90_stats, "minutes"])) if per90_stats else []
    required = list(dict.fromkeys([*KEY, target, *stats, *summed]))
    missing = sorted(set(required) - set(history.columns))
    if missing:
        raise ValueError(f"History is missing required columns: {missing}")
    if history[required].isna().any().any():
        raise ValueError("Required history values must not be missing.")
    for key in KEY:
        if not is_integer_dtype(history[key]) or (history[key] < 1).any():
            raise ValueError(f"{key} must contain positive integers.")
    for stat in dict.fromkeys([target, *stats, *summed]):
        if not is_numeric_dtype(history[stat]) or history[stat].isin([float("inf"), -float("inf")]).any():
            raise ValueError(f"{stat} must contain finite numeric values.")
    if history.duplicated(KEY).any():
        raise ValueError("History must have one row per player per gameweek; resolve duplicates upstream.")

    ordered = history.sort_values(KEY).reset_index(drop=True)
    labels = {window: f"last_{window}" for window in windows}
    if season_to_date:
        labels[None] = "season"
    blocks = []
    for _, player in ordered.groupby("element_id", sort=False):
        weeks = range(int(player.gameweek.min()), int(player.gameweek.max()) + 1)
        past = player.set_index("gameweek")[list(dict.fromkeys([*stats, *summed]))].reindex(weeks).shift(1)
        block = {}
        for window, label in labels.items():
            rolling = past.expanding(min_periods=1) if window is None else past.rolling(window=window, min_periods=1)
            block[f"history_count_{label}"] = rolling[stats[0]].count().loc[player.gameweek].fillna(0).to_numpy(dtype="int64")
            means = rolling[list(stats)].mean().loc[player.gameweek]
            for stat in stats:
                block[f"{stat}_mean_{label}"] = means[stat].to_numpy()
            if per90_stats:
                totals = rolling[summed].sum().loc[player.gameweek]
                minutes = totals.minutes.where(totals.minutes >= MIN_PER90_MINUTES)
                for stat in per90_stats:
                    block[f"{stat}_per90_{label}"] = (totals[stat] / minutes * 90).to_numpy()
        blocks.append(pd.DataFrame(block, index=player.index))
    features = pd.concat([ordered[[*KEY, target]], pd.concat(blocks).sort_index()], axis=1)

    return features


def main() -> None:
    """Save the rolling-only feature table using the existing configuration."""
    settings = load_config()["features"]
    features = build_rolling_features(
        read_table("history_file"),
        windows=settings["rolling_windows"],
        stats=settings["rolling_stats"],
        target=settings["target"],
    )
    write_table(features, "rolling_features_file")
    print("Rolling-only diagnostic table; use src.features.pipeline for the complete feature dataset.")


if __name__ == "__main__":
    main()
