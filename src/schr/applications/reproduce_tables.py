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
    CompiledSystemsRecord,
    GeometricPricingMode,
    ModelConfig,
    PricingAblationRecord,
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
    def resolve_default_followup_archive_path() -> Path | None:
        """Locate ``results/schr_followup_master_summary_a100.json`` if present.

        Returns:
            Path to the follow-up master archive when available, otherwise None.
        """
        relative = Path("results") / "schr_followup_master_summary_a100.json"
        cwd_candidate = Path.cwd() / relative
        if cwd_candidate.exists():
            return cwd_candidate
        repo_candidate = Path(__file__).resolve().parents[3] / relative
        if repo_candidate.exists():
            return repo_candidate
        return None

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

    @classmethod
    def verify_followup_controls(
        cls,
        scaling_controls: Sequence[ScalingEvaluationRecord],
    ) -> None:
        """Verify parameter counts for follow-up scaling controls and pricing variants.

        Args:
            scaling_controls: Validated follow-up scaling records across tiers.

        Raises:
            SchemaValidationError: If any control or iso-parameter invariant fails.
        """
        cls.verify_scaling_params(scaling_controls)
        pairwise_router = SphericalRouterConfig(
            arity=4,
            place_dim=4,
            num_sweeps=4,
            causal_window=128,
            pricing_mode=GeometricPricingMode.EXACT_MEAN_PAIRWISE,
        )
        pairwise_cfg = ModelConfig(
            architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
            vocab_size=50304,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=pairwise_router,
        )
        pairwise_non_emb = ArchitectureCostAnalyzer.non_embedding_params(pairwise_cfg)
        if pairwise_non_emb != 38_073_551:
            raise SchemaValidationError(
                f"Pairwise pricing 38M param mismatch: {pairwise_non_emb} != 38073551."
            )
        sliding_cfg = ModelConfig(
            architecture=RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE,
            vocab_size=50304,
            d_model=512,
            n_layers=12,
            n_heads=8,
        )
        sliding_non_emb = ArchitectureCostAnalyzer.non_embedding_params(sliding_cfg)
        if sliding_non_emb != 37_958_144:
            raise SchemaValidationError(
                f"Sliding-window RoPE 38M param mismatch: {sliding_non_emb} != 37958144."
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

    @staticmethod
    def _format_scaling_rows(records: Sequence[ScalingEvaluationRecord]) -> list[str]:
        """Format shared scaling-law and OOD evaluation table header and rows."""
        lines = [
            (
                f"{'Tier':<19} | {'Architecture':<52} | {'Non-Emb':>10} | "
                f"{'Total':>11} | {'FW NLL':>7} | {'FW PPL':>6} | "
                f"{'WT PPL':>6} | {'Cloze%':>6} | {'2x NLL':>7}"
            ),
            "-" * 151,
        ]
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
        return lines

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
            *cls._format_scaling_rows(records),
        ]

        large_cloze: dict[RoutingArchitecture, float] = {}
        for rec in records:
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
        val_win_mib = (
            ArchitectureCostAnalyzer.value_window_unfold_bytes(
                batch_size=16,
                sequence_length=512,
                feature_dim=512,
                causal_window=128,
                bytes_per_element=2,
            )
            / 1_048_576.0
        )
        coord_win_mib = (
            ArchitectureCostAnalyzer.value_window_unfold_bytes(
                batch_size=16,
                sequence_length=512,
                feature_dim=4,
                causal_window=128,
                bytes_per_element=2,
            )
            / 1_048_576.0
        )
        zero_ws_mib = (
            ArchitectureCostAnalyzer.routing_workspace_bytes(
                batch_size=16,
                sequence_length=512,
                d_model=512,
                place_dim=4,
                causal_window=128,
                num_sweeps=4,
                arity=4,
                is_zero_unfold=True,
                bytes_per_element=2,
            )
            / 1_048_576.0
        )
        kv_router = SphericalRouterConfig(arity=4, place_dim=4, num_sweeps=4, causal_window=128)
        rope_kv_bytes = ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
            ModelConfig(
                architecture=RoutingArchitecture.PAIRWISE_ROPE,
                d_model=512,
                n_layers=12,
                n_heads=8,
                router=kv_router,
            ),
            sequence_length=8192,
            bytes_per_element=2,
        )
        sw_kv_bytes = ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
            ModelConfig(
                architecture=RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE,
                d_model=512,
                n_layers=12,
                n_heads=8,
                router=kv_router,
            ),
            sequence_length=8192,
            bytes_per_element=2,
        )
        hyb_kv_bytes = ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
            ModelConfig(
                architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
                d_model=512,
                n_layers=12,
                n_heads=8,
                router=kv_router,
            ),
            sequence_length=8192,
            bytes_per_element=2,
        )
        pure_kv_bytes = ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
            ModelConfig(
                architecture=RoutingArchitecture.PURE_SCHR_SIMPLICIAL,
                d_model=512,
                n_layers=12,
                n_heads=8,
                router=kv_router,
            ),
            sequence_length=8192,
            bytes_per_element=2,
        )
        kv_reduction = rope_kv_bytes / pure_kv_bytes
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
            (
                f"Routing workspace (B=16, N=512, W=128, bf16): "
                f"4D value window = {val_win_mib:.2f} MiB vs "
                f"coord window = {coord_win_mib:.2f} MiB "
                f"| zero-unfold workspace = {zero_ws_mib:.2f} MiB"
            ),
            (
                f"Autoregressive KV-cache/seq (N=8192, L=12, d=512, bf16): "
                f"RoPE = {rope_kv_bytes / 1_048_576.0:.2f} MiB | "
                f"Hybrid SW = {sw_kv_bytes / 1_048_576.0:.2f} MiB | "
                f"Hybrid Simplicial = {hyb_kv_bytes / 1_048_576.0:.2f} MiB | "
                f"Pure Simplicial = {pure_kv_bytes / 1_048_576.0:.2f} MiB ({kv_reduction:.1f}x)"
            ),
        ]
        return "\n".join(lines)

    @staticmethod
    def format_followup_systems_table(
        records: Sequence[CompiledSystemsRecord],
    ) -> str:
        """Render the apples-to-apples compiled systems and N-scaling table as ASCII text.

        Args:
            records: Validated CompiledSystemsRecord entries across N in {512, 1024, 2048}.

        Returns:
            Formatted multi-line compiled systems table string.
        """
        lines = [
            "",
            "=== Follow-Up Apples-to-Apples Compiled Systems & Sequence-Length Scaling ===",
            (
                f"{'N (B)':<9} | {'Architecture':<56} | {'Eager tok/s':>11} | "
                f"{'Compiled tok/s':>14} | {'ms/step':>7} | {'VRAM GB':>7} | "
                f"{'Speedup':>7} | {'vs RoPE':>7}"
            ),
            "-" * 136,
        ]
        for rec in records:
            ctx_label = f"{rec.seq_len} ({rec.batch_size})"
            lines.append(
                f"{ctx_label:<9} | "
                f"{rec.architecture.display_label():<56} | "
                f"{rec.eager_tok_per_sec:>11,.0f} | "
                f"{rec.compiled_tok_per_sec:>14,.0f} | "
                f"{rec.compiled_ms_per_step:>7.1f} | "
                f"{rec.compiled_peak_vram_gb:>7.2f} | "
                f"{rec.compiled_speedup:>6.2f}x | "
                f"{rec.rel_vs_compiled_rope_pct:>6.1f}%"
            )
        return "\n".join(lines)

    @staticmethod
    def format_followup_pricing_table(record: PricingAblationRecord) -> str:
        """Render the 3-seed 38M geometric pricing ablation (hull vs pairwise) table.

        Args:
            record: Validated PricingAblationRecord summary.

        Returns:
            Formatted multi-line pricing ablation table string.
        """
        lines = [
            "",
            "=== Follow-Up 3-Seed 38M Geometric Pricing Ablation (Hull vs Pairwise) ===",
            (
                f"{'Pricing Mode':<36} | {'Val NLL':>15} | "
                f"{'Paired dNLL vs Hull':>28} | {'Compiled tok/s':>14} | {'VRAM GB':>7}"
            ),
            "-" * 112,
        ]
        hull_nll_str = f"{record.hull_nll_mean:.4f}+/-{record.hull_nll_sd:.4f}"
        pair_nll_str = f"{record.pairwise_nll_mean:.4f}+/-{record.pairwise_nll_sd:.4f}"
        delta_str = (
            f"{record.pairwise_minus_hull_dnll:+.4f} "
            f"(t={record.pairwise_minus_hull_t:+.3f}, p={record.pairwise_minus_hull_p:.3f})"
        )
        hull_vram = (
            f"{record.hull_compiled_peak_vram_gb:>7.2f}"
            if record.hull_compiled_peak_vram_gb is not None
            else "    ---"
        )
        pair_vram = (
            f"{record.pairwise_compiled_peak_vram_gb:>7.2f}"
            if record.pairwise_compiled_peak_vram_gb is not None
            else "    ---"
        )
        lines.append(
            f"{'Convex-Hull Width W(S) (Q=64)':<36} | "
            f"{hull_nll_str:>15} | "
            f"{'Reference':>28} | "
            f"{record.hull_compiled_tok_per_sec:>14,.0f} | "
            f"{hull_vram}"
        )
        lines.append(
            f"{'Exact Mean Pairwise d(S) (6 pairs)':<36} | "
            f"{pair_nll_str:>15} | "
            f"{delta_str:>28} | "
            f"{record.pairwise_compiled_tok_per_sec:>14,.0f} | "
            f"{pair_vram}"
        )
        return "\n".join(lines)

    @classmethod
    def format_followup_scaling_controls_table(
        cls,
        records: Sequence[ScalingEvaluationRecord],
    ) -> str:
        """Render the 14.2M and 85.0M/123.6M follow-up local-window scaling control table.

        Args:
            records: Validated ScalingEvaluationRecord entries for follow-up controls.

        Returns:
            Formatted multi-line local-window scaling controls table string.
        """
        lines = [
            "",
            "=== Follow-Up Local-Window & Scaling Controls (14.2M & 85.0M / 123.6M) ===",
            *cls._format_scaling_rows(records),
        ]
        return "\n".join(lines)

    @classmethod
    def run(
        cls,
        archive_path: Path,
        followup_archive_path: Path | None = None,
    ) -> str:
        """Load archives, verify all analytical invariants, and render the full report.

        Args:
            archive_path: Filesystem path to ``schr_master_summary_whitepaper_a100.json``.
            followup_archive_path: Optional path to ``schr_followup_master_summary_a100.json``;
                auto-detected next to ``archive_path`` when omitted.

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

        sections: list[str] = [
            cls.format_main_track_table(summary_records),
            cls.format_scaling_table(scaling_records),
            cls.format_calibrator_summary(ablation_count),
        ]

        resolved_followup = followup_archive_path
        if resolved_followup is None:
            sibling = archive_path.parent / "schr_followup_master_summary_a100.json"
            if sibling.exists():
                resolved_followup = sibling

        if resolved_followup is not None:
            followup_systems = BenchmarkArchiveReader.load_followup_systems_records(
                resolved_followup
            )
            followup_scaling = BenchmarkArchiveReader.load_followup_scaling_controls(
                resolved_followup
            )
            followup_pricing = BenchmarkArchiveReader.load_followup_pricing_ablation(
                resolved_followup
            )
            cls.verify_followup_controls(followup_scaling)
            sections.extend(
                [
                    cls.format_followup_systems_table(followup_systems),
                    cls.format_followup_pricing_table(followup_pricing),
                    cls.format_followup_scaling_controls_table(followup_scaling),
                ]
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
    parser.add_argument(
        "--followup-archive",
        type=Path,
        default=None,
        help="Optional path to schr_followup_master_summary_a100.json.",
    )
    parsed = parser.parse_args(list(argv) if argv is not None else None)
    archive_path = (
        parsed.archive
        if parsed.archive is not None
        else BenchmarkTableReporter.resolve_default_archive_path()
    )
    followup_path = parsed.followup_archive
    if followup_path is None and parsed.archive is None:
        followup_path = BenchmarkTableReporter.resolve_default_followup_archive_path()
    report = BenchmarkTableReporter.run(archive_path, followup_archive_path=followup_path)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
