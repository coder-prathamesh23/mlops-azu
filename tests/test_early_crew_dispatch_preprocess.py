import ast
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd


SOURCE = (
    Path(__file__).resolve().parents[1]
    / "mlops" / "src" / "early_crew_dispatch" / "inference" / "preprocess.py"
)


def load_functions():
    # Importing this pipeline script retrieves secrets and initializes Azure.
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    functions = ast.Module(
        body=[
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"preprocess_data", "main"}
        ],
        type_ignores=[],
    )
    namespace = {"pd": pd, "logger": logging.getLogger("preprocess_test")}
    exec(compile(functions, str(SOURCE), "exec"), namespace)
    return namespace


def incidents(times):
    count = len(times)
    return pd.DataFrame({
        "timeofchange": times,
        "createddatetime": ["2026-11-24 10:00:00"] * count,
        "status_value": ["New"] * count,
        "incidentcodes": ["Outage"] * count,
        "outagerecord_status": ["NotRestored"] * count,
        "mrid": [str(i) for i in range(count)],
        **{
            column: [None] * count
            for column in (
                "incidenthazards_mrid", "outagerecord_psrtype", "callsnumber",
                "troublecode", "last_updated_date", "outagerecord_isplanned",
            )
        },
    })


class PreprocessTimeTests(unittest.TestCase):
    def setUp(self):
        self.namespace = load_functions()
        self.preprocess = self.namespace["preprocess_data"]
        self.logger = self.namespace["logger"]

    def process_at(self, frame, now):
        clock = Mock(wraps=pd.Timestamp)
        fixed_now = pd.Timestamp(now)
        clock.now.side_effect = lambda tz: fixed_now.tz_convert(tz)
        with patch.object(pd, "Timestamp", clock):
            result = self.preprocess(frame)
        clock.now.assert_called_once_with(tz="America/Los_Angeles")
        return result

    def test_pacific_winter_and_summer_and_aware_instants(self):
        cases = [
            ("2026-11-24 11:30:00", "2026-11-24 19:45:00Z", "2026-11-24 19:30:00Z"),
            ("2026-07-24 11:30:00", "2026-07-24 18:45:00Z", "2026-07-24 18:30:00Z"),
            ("2026-11-24T11:30:00-08:00", "2026-11-24 19:45:00Z", "2026-11-24 19:30:00Z"),
            ("2026-07-24T11:30:00-07:00", "2026-07-24 18:45:00Z", "2026-07-24 18:30:00Z"),
            ("2026-11-24T19:30:00Z", "2026-11-24 19:45:00Z", "2026-11-24 19:30:00Z"),
            (pd.Timestamp("2026-11-24 11:30:00"), "2026-11-24 19:45:00Z", "2026-11-24 19:30:00Z"),
            ("2026-11-01T01:30:00-07:00", "2026-11-01 08:45:00Z", "2026-11-01 08:30:00Z"),
            ("2026-11-01T01:30:00-08:00", "2026-11-01 09:45:00Z", "2026-11-01 09:30:00Z"),
        ]
        for raw, now, expected in cases:
            with self.subTest(raw=raw):
                result = self.process_at(incidents([raw]), now)
                self.assertEqual(len(result), 1)
                self.assertEqual(result["timeofchange"].iloc[0], pd.Timestamp(expected))
                self.assertEqual(str(result["timeofchange"].dt.tz), "America/Los_Angeles")

    def test_mixed_formats_offsets_and_naive_values(self):
        frame = incidents([
            "2026-11-24 11:30:00", "2026-11-24T19:30:00Z",
            "2026-11-24T12:30:00-07:00", "11/24/2026 11:30 AM",
        ])
        result = self.process_at(frame, "2026-11-24 19:45:00Z")
        self.assertEqual(len(result), 4)
        self.assertTrue((result["timeofchange"] == pd.Timestamp("2026-11-24 19:30:00Z")).all())
        aware_only = self.process_at(frame.iloc[1:3], "2026-11-24 19:45:00Z")
        self.assertEqual(len(aware_only), 2)
        self.assertTrue((aware_only["timeofchange"] == pd.Timestamp("2026-11-24 19:30:00Z")).all())

    def test_failures_logged_before_exclusion_without_raw_values(self):
        bad_value = "malformed-private-value"
        frame = incidents([
            "2026-11-24 11:30:00", None, bad_value,
            "2026-11-01 01:30:00", "2026-03-08 02:30:00",
        ])
        with self.assertLogs(self.logger, level="INFO") as logs:
            result = self.process_at(frame, "2026-11-24 19:45:00Z")
        self.assertEqual(result.index.tolist(), ["0"])
        text = "\n".join(logs.output)
        for count in ("missing=1", "parse_failed=1", "dst_localization_failed=2", "usable=1"):
            self.assertIn(count, text)
        self.assertTrue(any(record.levelno == logging.WARNING for record in logs.records))
        self.assertIn("cutoff_local=2026-11-24 10:45:00-08:00", text)
        self.assertIn("min_local=2026-11-24 11:30:00-08:00", text)
        self.assertNotIn(bad_value, text)

    def test_cutoff_inclusive_and_existing_business_filters(self):
        frame = incidents([
            "2026-11-24 10:45:00", "2026-11-24 10:44:59",
            "2026-11-24 11:30:00", "2026-11-24 11:30:00",
            "2026-11-24 11:30:00", "2026-11-24 12:00:00",
        ])
        frame.loc[2, "status_value"] = "Closed"
        frame.loc[3, "incidentcodes"] = "Other"
        frame.loc[4, "outagerecord_status"] = "Restored"
        result = self.process_at(frame, "2026-11-24 19:45:00Z")
        self.assertEqual(result.index.tolist(), ["0", "5"])

    def test_local_lookback_is_one_elapsed_hour_across_dst(self):
        cases = [
            ("2026-11-01T01:15:00-08:00", [
                "2026-11-01T01:14:59-07:00",
                "2026-11-01T01:15:00-07:00",
                "2026-11-01T01:00:00-08:00",
            ]),
            ("2026-03-08T03:15:00-07:00", [
                "2026-03-08T01:14:59-08:00",
                "2026-03-08T01:15:00-08:00",
                "2026-03-08T03:00:00-07:00",
            ]),
        ]
        for now, times in cases:
            with self.subTest(now=now):
                result = self.process_at(incidents(times), now)
                self.assertEqual(result.index.tolist(), ["1", "2"])
                self.assertEqual(str(result["timeofchange"].dt.tz), "America/Los_Angeles")

    def test_all_unusable_nonempty_input_fails_with_error_log(self):
        for times in ([None], ["invalid"], ["2026-11-01 01:30:00"], ["2026-03-08 02:30:00"]):
            with self.subTest(times=times):
                with self.assertLogs(self.logger, level="WARNING") as logs:
                    with self.assertRaisesRegex(ValueError, "No usable timeofchange"):
                        self.preprocess(incidents(times))
                self.assertTrue(any(record.levelno == logging.ERROR for record in logs.records))

    def test_usable_but_old_and_empty_input_return_empty(self):
        for times in ([], ["2026-11-24 09:00:00"]):
            with self.subTest(times=times):
                result = self.process_at(incidents(times), "2026-11-24 19:45:00Z")
                self.assertTrue(result.empty)
                self.assertEqual(result.index.name, "incidentuid")

    def run_main(self, frame, output, skip):
        self.namespace.update({
            "json": json, "os": __import__("os"), "sys": sys,
            "AZ_TENANT_ID": "", "AZ_CLIENT_ID": "", "AZ_CLIENT_SECRET": "",
            "fabric_workspace_id": "", "fabric_lakehouse_id": "",
            "read_fabric_delta_table": Mock(return_value=frame),
            "call_llm": Mock(side_effect=AssertionError("Must not call LLM")),
        })
        args = SimpleNamespace(parameters="{}", output_data=output, skip_flag=skip)
        self.namespace["main"](args)

    def test_pipeline_preserves_legitimate_empty_bypass(self):
        with tempfile.TemporaryDirectory() as output, tempfile.TemporaryDirectory() as skip:
            with self.assertRaises(SystemExit) as stopped:
                self.run_main(incidents(["2000-01-01 12:00:00"]), output, skip)
            self.assertEqual(stopped.exception.code, 0)
            self.assertEqual((Path(skip) / "status.txt").read_text(), "True")
            self.assertEqual((Path(output) / "status.txt").read_text(), "True")

    def test_pipeline_all_unusable_raises_with_stack_trace_not_bypass(self):
        with tempfile.TemporaryDirectory() as output, tempfile.TemporaryDirectory() as skip:
            with self.assertLogs(self.logger, level="ERROR") as logs:
                with self.assertRaisesRegex(ValueError, "No usable timeofchange"):
                    self.run_main(incidents(["invalid"]), output, skip)
            self.assertTrue(any(record.exc_info for record in logs.records))
            self.assertFalse((Path(skip) / "status.txt").exists())
            self.assertFalse((Path(output) / "status.txt").exists())


if __name__ == "__main__":
    unittest.main()
