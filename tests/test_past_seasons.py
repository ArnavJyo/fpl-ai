"""Archive conversion, permanent caching, and past-season feature contracts."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests

from src.data.fpl_client import FplClient
from src.data.past_seasons import fetch_past_season, parse_past_season, read_past_season
from src.data.stages import run_past_seasons
from src.features.build_features import SNAPSHOT_COLUMNS, assemble_features, player_snapshot
from src.features.context import build_feature_history, build_team_results
from src.features.past import build_past_features
from src.models.data import load_feature_dataset


def archive_gameweeks() -> pd.DataFrame:
    rows = [
        # element, fixture, round, was_home, minutes, starts, points, xG, value, selected, in, out
        (1, 10, 1, True, 90, 1, 6, 0.4, 70, 100, 10, 1),
        (1, 20, 2, False, 90, 1, 2, 0.1, 71, 120, 20, 2),
        (1, 21, 3, True, 45, 0, 9, 0.9, 72, 130, 30, 3),   # rescheduled into GW2: a double
        (1, 20, 2, False, 90, 1, 2, 0.1, 71, 120, 20, 2),  # the archive sometimes repeats a row
        (2, 10, 1, False, 0, 0, 0, 0.0, 45, 5, 0, 0),
        (900, 10, 1, True, 90, 0, 3, 0.0, 15, 9, 0, 0),    # assistant manager, not a player
    ]
    columns = ["element", "fixture", "round", "was_home", "minutes", "starts", "total_points",
               "expected_goals", "value", "selected", "transfers_in", "transfers_out"]
    return pd.DataFrame(rows, columns=columns).assign(name="ignored", goals_scored=0)


def archive_players() -> pd.DataFrame:
    return pd.DataFrame({"id": [1, 2, 900], "element_type": [4, 1, 5], "team": [7, 8, 7], "web_name": ["a", "b", "c"]})


def archive_fixtures() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [10, 20, 21, 30], "event": [1, 2, 2, None],
        "kickoff_time": ["2025-08-16T14:00:00Z", "2025-08-23T14:00:00Z", "2025-08-26T19:00:00Z", None],
        "finished": [True, True, True, False], "team_h": [7, 9, 7, 8], "team_a": [8, 7, 9, 9],
        "team_h_score": [2, 0, 3, None], "team_a_score": [1, 1, 3, None], "stats": ["[]"] * 4,
    })


class ArchiveConversionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.season = parse_past_season(archive_gameweeks(), archive_players(), archive_fixtures())

    def test_performance_is_one_row_per_player_gameweek_with_doubles_summed(self) -> None:
        stats = self.season.stats
        self.assertEqual(list(zip(stats.element_id, stats.gameweek)), [(1, 1), (1, 2), (2, 1)])
        double = stats.iloc[1]
        self.assertEqual(double.minutes, 135)
        self.assertEqual(double.total_points, 11)
        self.assertAlmostEqual(double.expected_goals, 1.0)
        self.assertNotIn("name", stats.columns)

    def test_context_is_one_row_per_fixture_with_club_taken_from_the_fixture(self) -> None:
        spine = self.season.spine
        self.assertEqual(spine[["element_id", "fixture_id"]].values.tolist(), [[1, 10], [1, 20], [1, 21], [2, 10]])
        self.assertEqual(spine.own_team_id.tolist(), [7, 7, 7, 8])
        self.assertEqual(spine.gameweek.tolist(), [1, 2, 2, 1])
        self.assertEqual(spine.price_tenths.tolist(), [70, 71, 72, 45])
        self.assertEqual(self.season.fixture_stats.expected_goals.tolist(), [0.4, 0.1, 0.9, 0.0])

    def test_fixtures_and_players_use_the_project_schema(self) -> None:
        fixtures = self.season.fixtures
        self.assertEqual(fixtures.fixture_id.tolist(), [10, 20, 21, 30])
        self.assertEqual(str(fixtures.kickoff_time.dt.tz), "UTC")
        self.assertTrue(pd.isna(fixtures.gameweek.iloc[3]))
        self.assertEqual(fixtures.home_goals.iloc[2], 3)
        self.assertEqual(fixtures.home_team_id.tolist(), [7, 9, 7, 8])
        players = self.season.players
        self.assertEqual(players.element_id.tolist(), [1, 2])
        self.assertEqual(players.position.tolist(), ["FWD", "GKP"])


class ArchiveCacheTests(unittest.TestCase):
    def test_finished_seasons_download_once_even_when_refreshing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            client = FplClient("https://example.invalid/data", Path(directory), refresh=True)
            self.addCleanup(client.session.close)
            self.assertIsNone(read_past_season(Path(directory), "2025-26"))
            payloads = {
                "/2025-26/gws/merged_gw.csv": archive_gameweeks().to_csv(index=False),
                "/2025-26/players_raw.csv": archive_players().to_csv(index=False),
                "/2025-26/fixtures.csv": archive_fixtures().to_csv(index=False),
            }
            with patch.object(client, "_download", side_effect=payloads.__getitem__) as download:
                fetch_past_season(client, "2025-26")
                fetch_past_season(client, "2025-26")
            self.assertEqual(download.call_count, 3)
            season = read_past_season(Path(directory), "2025-26")
            self.assertEqual(len(season.stats), 3)
            self.assertEqual(season.spine.own_team_id.tolist(), [7, 7, 7, 8])


class ArchiveStageTests(unittest.TestCase):
    def run_stage(self, seasons: list[str], fetch) -> tuple[list[str], str]:
        settings = {"past_seasons": {"base_url": "https://example.invalid/data", "seasons": seasons}}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, \
             patch("src.data.stages.load_config", return_value=settings), \
             patch("src.data.stages.path_for", return_value=Path(directory)), \
             patch("src.data.stages.fetch_past_season", side_effect=fetch) as fetched, redirect_stdout(output):
            run_past_seasons()
        return [call.args[1] for call in fetched.call_args_list], output.getvalue()

    def test_every_configured_season_is_requested(self) -> None:
        seasons, _ = self.run_stage(["2024-25", "2025-26"], lambda client, season: None)
        self.assertEqual(seasons, ["2024-25", "2025-26"])
        self.assertEqual(self.run_stage([], AssertionError("network used"))[0], [])

    def test_an_unreachable_archive_warns_without_stopping_the_fpl_pipeline(self) -> None:
        def fail(client, season):
            raise requests.ConnectionError("offline")
        seasons, output = self.run_stage(["2024-25", "2025-26"], fail)
        self.assertEqual(seasons, ["2024-25", "2025-26"])
        self.assertIn("WARNING", output)
        self.assertIn("2025-26", output)


class PastFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.season = parse_past_season(archive_gameweeks(), archive_players(), archive_fixtures())
        self.arguments = dict(windows=[3], stats=["total_points", "minutes"], target="total_points",
                              before=pd.Timestamp("2026-08-21T17:30:00Z"))

    def test_rows_share_the_current_schema_and_use_only_earlier_weeks(self) -> None:
        past = build_past_features("2025-26", self.season, **self.arguments)
        self.assertEqual(past.season.unique().tolist(), ["2025-26"])
        self.assertEqual(list(zip(past.element_id, past.gameweek)), [(1, 1), (1, 2), (2, 1)])
        self.assertTrue(pd.isna(past.loc[0, "total_points_mean_last_3"]))
        self.assertEqual(past.loc[1, "total_points_mean_last_3"], 6)
        self.assertEqual(past.loc[1, "total_points"], 11)
        self.assertEqual(past.loc[1, "is_double"], 1)
        self.assertEqual(past.loc[1, "price_tenths_prior"], 70)
        self.assertEqual(past.loc[1, "position_FWD"], 1)
        self.assertTrue(past[SNAPSHOT_COLUMNS].isna().all().all())
        players = self.season.players.assign(
            price_tenths=50, form=0.0, selected_by_percent=1.0, availability_pct=100.0, status="a",
            is_penalty_taker=False, is_corner_taker=False, is_freekick_taker=False)
        history = build_feature_history(self.season.stats, self.season.spine, self.season.fixtures)
        results = build_team_results(self.season.fixtures, self.season.spine, self.season.fixture_stats)
        current, _, columns = assemble_features(
            history, players, self.season.fixtures, results, player_snapshot(players, 3), [3],
            ["total_points", "minutes"], "total_points", 3)
        self.assertEqual(past.columns.tolist(), ["season", *current.columns])
        self.assertTrue(set(columns).issubset(past.columns))

    def test_a_season_must_finish_before_the_current_one_starts(self) -> None:
        with self.assertRaisesRegex(ValueError, "before the current season"):
            build_past_features("2025-26", self.season, **{**self.arguments, "before": pd.Timestamp("2025-08-20T00:00:00Z")})

    def test_a_season_without_a_configured_statistic_is_skipped(self) -> None:
        arguments = {**self.arguments, "stats": ["total_points", "defensive_contribution"]}
        self.assertIsNone(build_past_features("2025-26", self.season, **arguments))

    def test_a_mid_gameweek_transfer_keeps_the_points_and_drops_the_context(self) -> None:
        self.season.spine.loc[self.season.spine.fixture_id == 21, "own_team_id"] = 9
        past = build_past_features("2025-26", self.season, **self.arguments)
        self.assertEqual(past.loc[1, "total_points"], 11)
        self.assertEqual(len(past), 3)


class PastDatasetTests(unittest.TestCase):
    def test_saved_past_rows_load_only_when_the_manifest_lists_them(self) -> None:
        history = pd.DataFrame({"element_id": [1, 1], "gameweek": [1, 2], "total_points": [2, 3], "form": [1.0, 2.0]})
        prediction = pd.DataFrame({"element_id": [1], "gameweek": [3], "form": [2.5]})
        past = pd.DataFrame({"season": ["2025-26"] * 2, "element_id": [1, 1], "gameweek": [1, 2],
                             "total_points": [5, 6], "form": [3.0, 4.0]})
        manifest = {"season_id": "x", "target": "total_points", "feature_columns": ["form"],
                    "finished_gameweeks": [1, 2], "prediction_gameweek": 3, "history_rows": 2, "prediction_rows": 1,
                    "past_seasons": [{"season": "2025-26", "rows": 2}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = {"features_file": "features.parquet", "prediction_features_file": "prediction.parquet",
                     "past_features_file": "past.parquet", "feature_manifest_file": "manifest.json"}
            settings = {"paths": {key: str(root / name) for key, name in names.items()}, "features": {"target": "total_points"}}
            history.to_parquet(root / "features.parquet")
            prediction.to_parquet(root / "prediction.parquet")
            past.to_parquet(root / "past.parquet")
            (root / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(load_feature_dataset(settings).past_rows, 2)
            (root / "manifest.json").write_text(json.dumps({**manifest, "past_seasons": [{"season": "2025-26", "rows": 3}]}))
            with self.assertRaisesRegex(ValueError, "Past-season row counts"):
                load_feature_dataset(settings)
            # A file left by an earlier run is not used unless this build produced it.
            (root / "manifest.json").write_text(json.dumps({**manifest, "past_seasons": []}))
            self.assertEqual(load_feature_dataset(settings).past_rows, 0)


if __name__ == "__main__":
    unittest.main()
