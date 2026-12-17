"""CLI entrypoint for verifying parameters, statistics, and benchmark summary tables."""

from __future__ import annotations

# standard library imports
import argparse
from collections.abc import Sequence
from pathlib import Path

# project library imports
from schr.complexity import ArchitectureCostAnalyzer
from schr.config import (
    ArchitectureSummaryRecord,
    ModelConfig,
    RoutingArchitecture,
    ScalingEvaluationRecord,
    SchemaValidationError,
    SphericalRouterConfig,
)
from schr.geometry import SudakovFerniqueCalibrator
from schr.statistics import BenchmarkArchiveReader, PairedExperimentEvaluator


class BenchmarkTableReporter:
    """Verifies archive integrity and renders formatted benchmark summary tables."""

    LAMBADA_TEST_SIZE: int = 5153

    @staticmethod
    def resolve_default_archive_path() -> Path:
        """Locate the canonical master summary JSON relative to CWD or package root.

        Returns:
            Path pointing to ``results/schr_master_summary_whitepaper_a100.json``.

        Raises:
            SchemaValidationError: If the archive file cannot be found in expected locations.
        """
        relative = Path("results") / "schr_master_summary_whitepaper_a100.json"
        cwd_candidate = Path.cwd() / relative
        if cwd_candidate.exists():
            return cwd_candidate
        repo_candidate = Path(__file__).resolve().parents[3] / relative
        if repo_candidate.exists():
            return repo_candidate
        raise SchemaValidationError(
            f"Unable to locate {relative}; pass --archive explicitly."
        )

    @staticmethod
    def verify_main_track_params(
        records: Sequence[ArchitectureSummaryRecord],
    ) -> None:
        """Verify analytical non-embedding parameter counts across all 8 architectures.

        Args:
            records: Aggregated 38M main-track summary records.

        Raises:
            SchemaValidationError: If any analytical parameter count disagrees with archive.
        """
        router_cfg = SphericalRouterConfig(
            arity=4,
            place_dim=4,
            num_sweeps=4,
            causal_window=128,
        )
        for record in records:
            cfg = ModelConfig(
                architecture=record.architecture,
                vocab_size=50304,
                d_model=512,
                n_layers=12,
                n_heads=8,
                router=router_cfg,
            )
            expected_non_emb = ArchitectureCostAnalyzer.non_embedding_params(cfg)
            if expected_non_emb != record.non_emb_params:
                raise SchemaValidationError(
                    f"Parameter mismatch for {record.architecture}: "
                    f"expected {expected_non_emb}, archive recorded {record.non_emb_params}."
                )

    @staticmethod
    def verify_scaling_params(
        records: Sequence[ScalingEvaluationRecord],
    ) -> None:
        """Verify non-embedding and total parameter counts across all scaling tiers.

        Args:
            records: Multi-scale evaluation records across 14M, 38M, and 85M tiers.

        Raises:
            SchemaValidationError: If any tier/architecture parameter count mismatches.
        """
        router_cfg = SphericalRouterConfig(
            arity=4,
            place_dim=4,
            num_sweeps=4,
            causal_window=128,
        )
        for record in records:
            cfg = ModelConfig(
                architecture=record.architecture,
                vocab_size=50304,
                d_model=record.d_model,
                n_layers=record.n_layers,
                n_heads=record.n_heads,
                router=router_cfg,
            )
            expected_non_emb = ArchitectureCostAnalyzer.non_embedding_params(cfg)
            expected_total = ArchitectureCostAnalyzer.total_params(cfg)
            if expected_non_emb != record.non_emb_params:
                raise SchemaValidationError(
                    f"Scaling non-emb mismatch ({record.tier}, {record.architecture}): "
                    f"{expected_non_emb} != {record.non_emb_params}."
                )
            if expected_total != record.total_params:
                raise SchemaValidationError(
                    f"Scaling total mismatch ({record.tier}, {record.architecture}): "
                    f"{expected_total} != {record.total_params}."
                )

    @staticmethod
    def verify_flops_table(
        flops_table: dict[int, dict[RoutingArchitecture, float]],
    ) -> None:
        """Verify analytical FLOPs/token scaling against archived MFLOPs measurements.

        Args:
            flops_table: Mapping from sequence length to archived MFLOPs by architecture.

        Raises:
            SchemaValidationError: If analytical FLOPs diverge beyond floating tolerance.
        """
        router_cfg = SphericalRouterConfig(
            arity=4,
            place_dim=4,
            num_sweeps=4,
            causal_window=128,
            num_width_dirs=64,
        )
        for seq_len, arch_map in flops_table.items():
            for architecture, recorded_mflops in arch_map.items():
                cfg = ModelConfig(
                    architecture=architecture,
                    vocab_size=50304,
                    d_model=512,
                    n_layers=12,
                    n_heads=8,
                    router=router_cfg,
                    mlp_hidden=1360,
                )
                computed_mflops = (
                    ArchitectureCostAnalyzer.forward_flops_per_token(cfg, seq_len) / 1.0e6
                )
                if abs(computed_mflops - recorded_mflops) > 1.0e-6:
                    raise SchemaValidationError(
                        f"FLOPs mismatch at N={seq_len} for {architecture}: "
                        f"computed {computed_mflops:.6f}, archive {recorded_mflops:.6f}."
                    )

    @staticmethod
    def format_main_track_table(
        records: Sequence[ArchitectureSummaryRecord],
    ) -> str:
        """Render the 8-architecture 38M main-track comparison table as ASCII text.

        Args:
            records: Validated 8-architecture summary records.

        Returns:
            Formatted multi-line table string.
        """
        lines = [
            "=== 8-Architecture Iso-Parameter Main Track (38M Non-Emb, 3 Seeds, 196.6M Tok) ===",
            (
                f"{'Architecture':<56} | {'Params':>10} | {'XOR (%)':>11} | "
                f"{'Val NLL':>15} | {'dNLL (p-val)':>18} | {'PPL':>12} | "
                f"{'Hull W':>7} | {'Ratio':>6}"
            ),
            "-" * 151,
        ]
        for rec in records:
            xor_str = f"{rec.xor_acc_mean:4.1f}+/-{rec.xor_acc_sd:3.1f}"
            nll_str = f"{rec.val_nll_mean:.4f}+/-{rec.val_nll_sd:.4f}"
            ppl_str = f"{rec.val_ppl_mean:6.2f}+/-{rec.val_ppl_sd:4.2f}"
            if rec.architecture == RoutingArchitecture.PAIRWISE_ROPE:
                delta_str = "Baseline"
                hull_str = "---"
                ratio_str = "---"
            else:
                assert rec.paired_delta_nll is not None
                assert rec.paired_p_value is not None
                delta_str = f"{rec.paired_delta_nll:+.4f} (p={rec.paired_p_value:.3f})"
                hull_str = f"{rec.hull_cost_mean:7.3f}"
                ratio_str = f"{rec.wire_ratio_mean:5.2f}x"
            lines.append(
                f"{rec.architecture.display_label():<56} | "
                f"{rec.non_emb_params:>10,} | "
                f"{xor_str:>11} | "
                f"{nll_str:>15} | "
                f"{delta_str:>18} | "
                f"{ppl_str:>12} | "
                f"{hull_str:>7} | "
                f"{ratio_str:>6}"
            )
        return "\n".join(lines)

    @classmethod
    def format_scaling_table(
        cls,
        records: Sequence[ScalingEvaluationRecord],
    ) -> str:
        """Render the 3-tier scaling law and zero-shot OOD table with LAMBADA z-test.

        Args:
            records: Validated scaling evaluation records.

        Returns:
            Formatted multi-line scaling and OOD summary string.
        """
        lines = [
            "",
            "=== 3-Tier Iso-Parameter Scaling Law & Zero-Shot OOD Evaluation ===",
            (
                f"{'Tier':<19} | {'Architecture':<52} | {'Non-Emb':>10} | "
                f"{'Total':>11} | {'FW NLL':>7} | {'FW PPL':>6} | "
                f"{'WT PPL':>6} | {'Cloze%':>6} | {'2x NLL':>7}"
            ),
            "-" * 151,
        ]

        large_cloze: dict[RoutingArchitecture, float] = {}
        for rec in records:
            wt_str = f"{rec.wikitext_ppl:6.2f}" if rec.wikitext_ppl is not None else "   ---"
            cl_str = f"{rec.cloze_acc:6.2f}" if rec.cloze_acc is not None else "   ---"
            ex_str = (
                f"{rec.extrap_second_half_nll:7.4f}"
                if rec.extrap_second_half_nll is not None
                else "    ---"
            )
            lines.append(
                f"{rec.tier:<19} | "
                f"{rec.architecture.display_label():<52} | "
                f"{rec.non_emb_params:>10,} | "
                f"{rec.total_params:>11,} | "
                f"{rec.final_nll:7.4f} | "
                f"{rec.final_ppl:6.2f} | "
                f"{wt_str:>6} | "
                f"{cl_str:>6} | "
                f"{ex_str:>7}"
            )
            if rec.tier == "large_85M_gpt2small" and rec.cloze_acc is not None:
                large_cloze[rec.architecture] = rec.cloze_acc

        simplicial_acc = large_cloze.get(RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL)
        baseline_acc = large_cloze.get(RoutingArchitecture.PAIRWISE_ROPE)
        if simplicial_acc is not None and baseline_acc is not None:
            z_res = PairedExperimentEvaluator.two_proportion_z_test(
                simplicial_acc,
                baseline_acc,
                sample_size=cls.LAMBADA_TEST_SIZE,
                is_percentage=True,
            )
            lines.append(
                f"LAMBADA Cloze (N={cls.LAMBADA_TEST_SIZE}, 85M Tier): "
                f"{simplicial_acc:.2f}% vs {baseline_acc:.2f}% -> "
                f"z = {z_res.z_statistic:+.3f}, p = {z_res.p_value:.4f}"
            )
        return "\n".join(lines)

    @staticmethod
    def format_calibrator_summary(ablation_count: int) -> str:
        """Render analytical Sudakov-Fernique geometry and gather-traffic verification.

        Args:
            ablation_count: Verified count of (k, tau, m) ablation grid entries.

        Returns:
            Formatted summary string.
        """
        c_four = SudakovFerniqueCalibrator.projection_constant(4)
        ratios = ", ".join(
            f"k={arity}: {SudakovFerniqueCalibrator.regular_simplex_wire_ratio(arity):.4f}x"
            for arity in (2, 3, 4, 6)
        )
        priced_deg = SudakovFerniqueCalibrator.implied_spherical_cone_angle_deg(
            hull_width=1.437,
            wire_ratio=3.29,
            arity=4,
            place_dim=4,
        )
        dilated_deg = SudakovFerniqueCalibrator.implied_spherical_cone_angle_deg(
            hull_width=4.348,
            wire_ratio=3.31,
            arity=4,
            place_dim=4,
        )
        gather_ratio = ArchitectureCostAnalyzer.unfold_gather_element_ratio(
            sequence_length=512,
            causal_window=128,
            num_sweeps=4,
            arity=4,
        )
        lines = [
            "",
            "=== Analytical Calibration & Systems Verification ===",
            f"Sudakov-Fernique projection c_4 = {c_four:.6f} | Gaussian simplex ratios: {ratios}",
            (
                f"Implied spherical cone angle (k=4, m=4): "
                f"priced hull = {priced_deg:.2f} deg vs fixed dilated = {dilated_deg:.2f} deg"
            ),
            (
                f"Zero-unfold gather traffic reduction (N=512, W=128, A=4, k=4): "
                f"{gather_ratio:.2f}x | Verified ablation cells: {ablation_count}"
            ),
        ]
        return "\n".join(lines)

    @classmethod
    def run(cls, archive_path: Path) -> str:
        """Load archive, verify all analytical invariants, and render the full report.

        Args:
            archive_path: Filesystem path to ``schr_master_summary_whitepaper_a100.json``.

        Returns:
            Complete formatted verification and table report.
        """
        summary_records = BenchmarkArchiveReader.summarize_main_track(archive_path)
        scaling_records = BenchmarkArchiveReader.load_scaling_evaluations(archive_path)
        flops_table = BenchmarkArchiveReader.load_systems_flops_table(archive_path)
        ablation_count = BenchmarkArchiveReader.load_ablation_entry_count(archive_path)

        cls.verify_main_track_params(summary_records)
        cls.verify_scaling_params(scaling_records)
        cls.verify_flops_table(flops_table)

        sections = (
            cls.format_main_track_table(summary_records),
            cls.format_scaling_table(scaling_records),
            cls.format_calibrator_summary(ablation_count),
        )
        return "\n".join(sections)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint verifying SCHR parameter counts, paired stats, and summary tables.

    Args:
        argv: Optional command-line arguments; uses ``sys.argv[1:]`` when None.

    Returns:
        Exit status code (0 on full verification success).
    """
    parser = argparse.ArgumentParser(
        description="Verify SCHR parameter counts, paired statistics, and summary tables."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Path to schr_master_summary_whitepaper_a100.json.",
    )
    parsed = parser.parse_args(list(argv) if argv is not None else None)
    archive_path = (
        parsed.archive
        if parsed.archive is not None
        else BenchmarkTableReporter.resolve_default_archive_path()
    )
    report = BenchmarkTableReporter.run(archive_path)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
