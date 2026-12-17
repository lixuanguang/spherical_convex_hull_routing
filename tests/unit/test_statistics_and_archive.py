"""Unit tests for statistical inference, archive validation, and CLI reproduction."""

from __future__ import annotations

# standard library imports
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

# project library imports
from schr import (
    ArchitectureSummaryRecord,
    BenchmarkArchiveReader,
    PairedExperimentEvaluator,
    RoutingArchitecture,
    ScalingEvaluationRecord,
    SchemaValidationError,
)
from schr.applications.reproduce_tables import main as run_reproduce_cli


class TestPairedExperimentEvaluator(unittest.TestCase):
    """Tests for pure-stdlib Student-t and two-proportion z-test routines."""

    def test_sample_mean_and_bessel_sd(self) -> None:
        """Verify arithmetic mean and Bessel-corrected sample SD (ddof=1)."""
        series = (4.127558588981628, 4.127193212509155, 4.134943723678589)
        self.assertAlmostEqual(PairedExperimentEvaluator.mean(series), 4.1298985, places=6)
        self.assertAlmostEqual(PairedExperimentEvaluator.sample_std(series), 0.0043732, places=6)
        with self.assertRaises(ValueError):
            PairedExperimentEvaluator.sample_std((1.0,))

    def test_student_t_p_value_matches_analytical_identities(self) -> None:
        """Verify incomplete-beta Student-t p-values match closed-form df=1 and df=2 laws."""
        self.assertAlmostEqual(
            PairedExperimentEvaluator.student_t_two_sided_p_value(1.0, 1),
            0.5,
            places=12,
        )
        self.assertAlmostEqual(
            PairedExperimentEvaluator.student_t_two_sided_p_value(math.sqrt(3.0), 1),
            1.0 / 3.0,
            places=12,
        )
        for t_val in (0.0, 0.5, 1.5, 4.302652729911275, 10.0):
            expected_df2 = 1.0 - abs(t_val) / math.sqrt(t_val * t_val + 2.0)
            computed = PairedExperimentEvaluator.student_t_two_sided_p_value(t_val, 2)
            self.assertAlmostEqual(computed, expected_df2, places=12)
        self.assertAlmostEqual(
            PairedExperimentEvaluator.student_t_two_sided_p_value(2.2281388519649385, 10),
            0.05,
            places=10,
        )

    def test_paired_t_test_on_three_seed_nll(self) -> None:
        """Verify paired t-test recovers exact Table 1 delta-NLL and p-value."""
        simplicial_nlls = (4.127558588981628, 4.127193212509155, 4.134943723678589)
        baseline_nlls = (4.159, 4.1704, 4.1595)
        result = PairedExperimentEvaluator.paired_t_test(simplicial_nlls, baseline_nlls)
        self.assertEqual(result.degrees_of_freedom, 2)
        self.assertAlmostEqual(result.mean_delta, -0.03306816, places=6)
        self.assertAlmostEqual(result.p_value, 0.02606, places=4)

    def test_two_proportion_z_test_for_lambada_cloze(self) -> None:
        """Verify two-proportion z-test matches LAMBADA 7.98% vs 6.87% (N=5153)."""
        res_pct = PairedExperimentEvaluator.two_proportion_z_test(
            7.98, 6.87, sample_size=5153, is_percentage=True
        )
        res_prop = PairedExperimentEvaluator.two_proportion_z_test(
            0.0798, 0.0687, sample_size=5153, is_percentage=False
        )
        self.assertAlmostEqual(res_pct.z_statistic, 2.149032, places=5)
        self.assertAlmostEqual(res_pct.p_value, 0.031632, places=5)
        self.assertAlmostEqual(res_pct.z_statistic, res_prop.z_statistic, places=12)
        with self.assertRaises(ValueError):
            PairedExperimentEvaluator.two_proportion_z_test(7.98, 6.87, 5153, is_percentage=False)


class TestBenchmarkArchiveReader(unittest.TestCase):
    """Tests for validated master summary ingestion and CLI table reproduction."""

    @staticmethod
    def _archive_path() -> Path:
        """Locate the repository master benchmark JSON archive."""
        return (
            Path(__file__).resolve().parents[2]
            / "results"
            / "schr_master_summary_whitepaper_a100.json"
        )

    def test_summarize_main_track_returns_eight_architectures(self) -> None:
        """Verify main-track summary returns all 8 canonical architectures with statistics."""
        records = BenchmarkArchiveReader.summarize_main_track(self._archive_path())
        self.assertEqual(len(records), 8)
        by_arch: dict[RoutingArchitecture, ArchitectureSummaryRecord] = {
            rec.architecture: rec for rec in records
        }
        baseline = by_arch[RoutingArchitecture.PAIRWISE_ROPE]
        self.assertIsNone(baseline.paired_delta_nll)
        self.assertEqual(baseline.non_emb_params, 37_958_144)

        simplicial = by_arch[RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL]
        self.assertEqual(simplicial.non_emb_params, 38_073_551)
        self.assertIsNotNone(simplicial.paired_delta_nll)
        self.assertIsNotNone(simplicial.paired_p_value)
        assert simplicial.paired_delta_nll is not None
        assert simplicial.paired_p_value is not None
        self.assertAlmostEqual(simplicial.paired_delta_nll, -0.0331, places=4)
        self.assertAlmostEqual(simplicial.paired_p_value, 0.0261, places=4)

    def test_load_scaling_evaluations_includes_full_ood_fields(self) -> None:
        """Verify 14M and 85M scaling records contain cloze_word_ppl and first-half NLL."""
        records = BenchmarkArchiveReader.load_scaling_evaluations(self._archive_path())
        self.assertEqual(len(records), 9)
        by_key: dict[tuple[str, RoutingArchitecture], ScalingEvaluationRecord] = {
            (rec.tier, rec.architecture): rec for rec in records
        }
        large_simplicial = by_key[
            ("large_85M_gpt2small", RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL)
        ]
        self.assertTrue(large_simplicial.has_ood_eval)
        self.assertIsNotNone(large_simplicial.cloze_word_ppl)
        self.assertIsNotNone(large_simplicial.extrap_first_half_nll)
        assert large_simplicial.cloze_word_ppl is not None
        assert large_simplicial.extrap_first_half_nll is not None
        self.assertAlmostEqual(large_simplicial.cloze_word_ppl, 721.1347, places=3)
        self.assertAlmostEqual(large_simplicial.extrap_first_half_nll, 3.8649, places=4)
        self.assertEqual(BenchmarkArchiveReader.load_ablation_entry_count(self._archive_path()), 21)

    def test_refuses_unknown_schema_header(self) -> None:
        """Verify unknown or missing schema_name raises SchemaValidationError."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_path = Path(tmp_dir) / "bad_schema.json"
            bad_path.write_text(
                json.dumps({"schema_name": "unexpected_legacy_payload"}),
                encoding="utf-8",
            )
            with self.assertRaises(SchemaValidationError):
                BenchmarkArchiveReader.load_validated_archive(bad_path)

            missing_path = Path(tmp_dir) / "missing_schema.json"
            missing_path.write_text(json.dumps({"cell2_3seed_baselines": {}}), encoding="utf-8")
            with self.assertRaises(SchemaValidationError):
                BenchmarkArchiveReader.load_validated_archive(missing_path)

    def test_reproduce_tables_cli_runs_cleanly(self) -> None:
        """Verify CLI table reproduction entrypoint exits 0 and prints verified summaries."""
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exit_code = run_reproduce_cli(["--archive", str(self._archive_path())])
        output = buffer.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("38,073,551", output)
        self.assertIn("LAMBADA Cloze (N=5153, 85M Tier)", output)


if __name__ == "__main__":
    unittest.main()
