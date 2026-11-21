"""Convert a public archive of finished FPL seasons into this project's tables.

The official API only serves the current season per gameweek. The archive
stores the same API fields as CSV: one row per player per fixture, plus the
season's fixtures and player list. Player and club IDs are reassigned every
season, so each season is a separate, self-contained set of tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import POSITION_NAMES
from src.data.fpl_client import FplClient
from src.data.parse_event_live import FLOAT_STATS, INT_STATS

# Local file name -> path below the season's directory in the archive.
FILES = {"merged_gw.csv": "gws/merged_gw.csv", "players_raw.csv": "players_raw.csv", "fixtures.csv": "fixtures.csv"}


@dataclass
class PastSeason:
    stats: pd.DataFrame          # one row per player per gameweek, like gw_stats
    spine: pd.DataFrame          # one row per player per fixture, like spine
    fixtures: pd.DataFrame       # one row per match, like fixtures
    fixture_stats: pd.DataFrame  # per-fixture xG for club-level results
    players: pd.DataFrame        # element_id, team_id, position


def parse_past_season(gameweeks: pd.DataFrame, players_raw: pd.DataFrame, fixtures_raw: pd.DataFrame) -> PastSeason:
    """Drop non-players and repeated rows; take club and gameweek from the fixture.

    The fixture's final gameweek is used because a rescheduled match is
    recorded under the week it was played in, as the live API reports it.
    Older seasons lack newer statistics; only columns that exist are kept.
    """
    players = players_raw.loc[players_raw.element_type.isin(POSITION_NAMES), ["id", "team", "element_type"]]
    players = players.rename(columns={"id": "element_id", "team": "team_id"})
    players["position"] = players.element_type.map(POSITION_NAMES)
    players = players.drop(columns="element_type").sort_values("element_id").reset_index(drop=True)
    fixtures = pd.DataFrame({
        "fixture_id": fixtures_raw.id.astype("int64"),
        "gameweek": fixtures_raw.event.astype("Int64"),
        "kickoff_time": pd.to_datetime(fixtures_raw.kickoff_time, utc=True),
        "finished": fixtures_raw.finished.astype(bool),
        "home_team_id": fixtures_raw.team_h.astype("int64"),
        "away_team_id": fixtures_raw.team_a.astype("int64"),
        "home_goals": fixtures_raw.team_h_score.astype("Int64"),
        "away_goals": fixtures_raw.team_a_score.astype("Int64"),
    })
    by_fixture = fixtures.set_index("fixture_id")
    rows = gameweeks.rename(columns={"element": "element_id", "fixture": "fixture_id", "value": "price_tenths"})
    rows = rows.drop_duplicates(["element_id", "fixture_id"])
    rows = rows[rows.element_id.isin(players.element_id) & rows.fixture_id.map(by_fixture.gameweek).notna()].copy()
    rows["gameweek"] = rows.fixture_id.map(by_fixture.gameweek).astype("int64")
    home = rows.was_home.astype(str).str.lower().eq("true")
    rows["own_team_id"] = np.where(home, rows.fixture_id.map(by_fixture.home_team_id), rows.fixture_id.map(by_fixture.away_team_id))
    rows = rows.sort_values(["element_id", "gameweek", "fixture_id"]).reset_index(drop=True)
    available = [column for column in [*INT_STATS, *FLOAT_STATS] if column in rows.columns]
    stats = rows.groupby(["element_id", "gameweek"], as_index=False)[available].sum()
    spine = rows[["element_id", "gameweek", "fixture_id", "own_team_id", "price_tenths",
                  "selected", "transfers_in", "transfers_out"]].copy()
    fixture_stats = rows[["element_id", "fixture_id", "expected_goals"]].astype({"expected_goals": float})
    return PastSeason(stats, spine, fixtures, fixture_stats, players)


def fetch_past_season(client: FplClient, season: str) -> None:
    """Download a finished season once; it never changes, so refresh is ignored."""
    for name, path in FILES.items():
        client.get_text(f"/{season}/{path}", f"{season}/{name}", permanent=True)


def read_past_season(directory: Path, season: str) -> PastSeason | None:
    """Parse a cached season without fetching; None when it was never downloaded."""
    paths = [directory / season / name for name in FILES]
    if not all(path.exists() for path in paths):
        return None
    gameweeks, players_raw, fixtures_raw = (pd.read_csv(path, low_memory=False) for path in paths)
    return parse_past_season(gameweeks, players_raw, fixtures_raw)
