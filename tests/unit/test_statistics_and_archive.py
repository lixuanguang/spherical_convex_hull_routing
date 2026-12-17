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
    CompiledSystemsRecord,
    PairedExperimentEvaluator,
    PricingAblationRecord,
    RoutingArchitecture,
    ScalingEvaluationRecord,
    SchemaValidationError,
)
from schr.applications.reproduce_tables import BenchmarkTableReporter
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

    @staticmethod
    def _followup_archive_path() -> Path:
        """Locate the repository follow-up master summary JSON archive."""
        return (
            Path(__file__).resolve().parents[2]
            / "results"
            / "schr_followup_master_summary_a100.json"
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

            bad_followup = Path(tmp_dir) / "bad_followup.json"
            bad_followup.write_text(
                json.dumps({"schema_name": "schr_benchmark_summary"}),
                encoding="utf-8",
            )
            with self.assertRaises(SchemaValidationError):
                BenchmarkArchiveReader.load_validated_followup_archive(bad_followup)

    def test_load_followup_systems_scaling_and_pricing_archive(self) -> None:
        """Verify follow-up systems, scaling controls, and pricing ablation ingestion."""
        followup_path = self._followup_archive_path()
        systems = BenchmarkArchiveReader.load_followup_systems_records(followup_path)
        self.assertEqual(len(systems), 15)
        by_sys: dict[tuple[int, RoutingArchitecture], CompiledSystemsRecord] = {
            (rec.seq_len, rec.architecture): rec for rec in systems
        }
        simplicial_2048 = by_sys[(2048, RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL)]
        self.assertEqual(simplicial_2048.batch_size, 4)
        self.assertAlmostEqual(simplicial_2048.compiled_tok_per_sec, 154424.14, places=1)
        self.assertAlmostEqual(simplicial_2048.rel_vs_compiled_rope_pct, 75.80, places=1)

        controls = BenchmarkArchiveReader.load_followup_scaling_controls(followup_path)
        self.assertEqual(len(controls), 10)
        BenchmarkTableReporter.verify_followup_controls(controls)
        by_ctrl: dict[tuple[str, RoutingArchitecture], ScalingEvaluationRecord] = {
            (rec.tier, rec.architecture): rec for rec in controls
        }
        sw_85m = by_ctrl[
            ("large_85M_gpt2small", RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE)
        ]
        self.assertEqual(sw_85m.non_emb_params, 84_953_856)
        self.assertEqual(sw_85m.total_params, 123_587_328)
        self.assertIsNotNone(sw_85m.extrap_second_half_nll)
        assert sw_85m.extrap_second_half_nll is not None
        self.assertAlmostEqual(sw_85m.extrap_second_half_nll, 3.9755, places=4)

        pricing = BenchmarkArchiveReader.load_followup_pricing_ablation(followup_path)
        self.assertIsInstance(pricing, PricingAblationRecord)
        self.assertAlmostEqual(pricing.hull_nll_mean, 4.1299, places=4)
        self.assertAlmostEqual(pricing.pairwise_nll_mean, 4.1320, places=4)
        self.assertAlmostEqual(pricing.pairwise_minus_hull_dnll, 0.0021, places=4)
        self.assertAlmostEqual(pricing.pairwise_minus_hull_p, 0.3696, places=4)
        self.assertAlmostEqual(pricing.pairwise_compiled_tok_per_sec, 165334.47, places=1)

        with self.assertRaises(ValueError):
            PricingAblationRecord(
                hull_nll_mean=4.1,
                hull_nll_sd=0.01,
                pairwise_nll_mean=4.1,
                pairwise_nll_sd=0.01,
                pairwise_minus_hull_dnll=0.0,
                pairwise_minus_hull_sd=0.01,
                pairwise_minus_hull_t=0.0,
                pairwise_minus_hull_p=1.5,
                hull_compiled_tok_per_sec=100.0,
                pairwise_compiled_tok_per_sec=100.0,
            )

    def test_followup_scaling_omitted_telemetry_fields_stay_none(self) -> None:
        """Verify omitted hull_cost, final_wire_ratio, and tok_per_sec are None, not sentinels."""
        payload = {
            "schema_name": "schr_followup_summary",
            "vulnerability_1_systems_compiled": {},
            "vulnerability_2_scaling_controls": {
                "small_14M": {
                    "hybrid_sliding_window_rope_1to3": {
                        "non_emb_params": 14162304,
                        "final_nll": 4.25,
                        "final_ppl": 70.10,
                    }
                }
            },
            "vulnerability_3_pricing_ablation": {},
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            archive_file = Path(tmp_dir) / "followup_missing_telemetry.json"
            archive_file.write_text(json.dumps(payload), encoding="utf-8")
            controls = BenchmarkArchiveReader.load_followup_scaling_controls(archive_file)
            self.assertEqual(len(controls), 1)
            rec = controls[0]
            self.assertIsNone(rec.hull_cost)
            self.assertIsNone(rec.final_wire_ratio)
            self.assertIsNone(rec.tok_per_sec)

        with self.assertRaises(ValueError):
            ScalingEvaluationRecord(
                tier="small_14M",
                architecture=RoutingArchitecture.PAIRWISE_ROPE,
                d_model=384,
                n_layers=8,
                n_heads=6,
                non_emb_params=14_162_304,
                total_params=33_479_040,
                final_nll=4.25,
                final_ppl=70.10,
                hull_cost=-0.1,
            )
        with self.assertRaises(ValueError):
            ScalingEvaluationRecord(
                tier="small_14M",
                architecture=RoutingArchitecture.PAIRWISE_ROPE,
                d_model=384,
                n_layers=8,
                n_heads=6,
                non_emb_params=14_162_304,
                total_params=33_479_040,
                final_nll=4.25,
                final_ppl=70.10,
                tok_per_sec=0.0,
            )

    def test_reproduce_tables_cli_runs_cleanly(self) -> None:
        """Verify CLI table reproduction entrypoint exits 0 and prints verified summaries."""
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exit_code = run_reproduce_cli(
                [
                    "--archive",
                    str(self._archive_path()),
                    "--followup-archive",
                    str(self._followup_archive_path()),
                ]
            )
        output = buffer.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("38,073,551", output)
        self.assertIn("LAMBADA Cloze (N=5153, 85M Tier)", output)
        self.assertIn("Autoregressive KV-cache/seq (N=8192, L=12, d=512, bf16)", output)
        self.assertIn("Follow-Up Apples-to-Apples Compiled Systems", output)
        self.assertIn("p=0.370", output)
        self.assertIn("Hybrid Sliding-Window RoPE 1:3", output)


if __name__ == "__main__":
    unittest.main()
