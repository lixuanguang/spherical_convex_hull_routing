"""Paired statistical hypothesis testing and validated benchmark archive ingestion."""

from __future__ import annotations

# standard library imports
from collections.abc import Sequence
import json
import math
from pathlib import Path

# project library imports
from schr.config import (
    ArchitectureSummaryRecord,
    CompiledSystemsRecord,
    PairedComparisonStats,
    PricingAblationRecord,
    RangeValidator,
    RoutingArchitecture,
    ScalingEvaluationRecord,
    SchemaValidationError,
    TwoProportionZTestResult,
)


class PairedExperimentEvaluator:
    """Exact pure-stdlib statistical inference for multi-seed and cloze evaluations."""

    CONTINUED_FRACTION_MAX_ITER: int = 200
    CONTINUED_FRACTION_EPS: float = 3.0e-15
    CONTINUED_FRACTION_TINY: float = 1.0e-300
    ZERO_SE_FLOOR: float = 1.0e-12

    @staticmethod
    def mean(values: Sequence[float]) -> float:
        """Compute the arithmetic mean of a non-empty numeric sequence.

        Args:
            values: Non-empty sequence of finite numeric observations.

        Returns:
            Sample arithmetic mean.

        Raises:
            ValueError: If ``values`` is empty or contains non-finite numbers.
        """
        if not values:
            raise ValueError("values must not be empty.")
        total = 0.0
        for idx, raw_val in enumerate(values):
            RangeValidator.require_finite_float(raw_val, f"values[{idx}]")
            total += float(raw_val)
        return total / len(values)

    @classmethod
    def sample_std(cls, values: Sequence[float], ddof: int = 1) -> float:
        """Compute the sample standard deviation with configurable degrees of freedom.

        Args:
            values: Sequence of numeric observations with ``len(values) > ddof``.
            ddof: Delta degrees of freedom (default 1 for Bessel-corrected SD).

        Returns:
            Non-negative sample standard deviation.

        Raises:
            ValueError: If ``len(values) <= ddof`` or ``ddof < 0``.
        """
        RangeValidator.require_positive_int(ddof, "ddof", minimum=0)
        count = len(values)
        if count <= ddof:
            raise ValueError(f"Need more than ddof={ddof} observations, got {count}.")
        avg = cls.mean(values)
        sq_sum = sum((float(val) - avg) ** 2 for val in values)
        return math.sqrt(sq_sum / (count - ddof))

    @classmethod
    def _beta_continued_fraction(cls, param_a: float, param_b: float, x_val: float) -> float:
        """Evaluate Lentz modified continued fraction for incomplete beta I_x(a, b)."""
        qab = param_a + param_b
        qap = param_a + 1.0
        qam = param_a - 1.0
        coeff_c = 1.0
        coeff_d = 1.0 - qab * x_val / qap
        if abs(coeff_d) < cls.CONTINUED_FRACTION_TINY:
            coeff_d = cls.CONTINUED_FRACTION_TINY
        coeff_d = 1.0 / coeff_d
        result = coeff_d

        for step in range(1, cls.CONTINUED_FRACTION_MAX_ITER + 1):
            two_m = 2.0 * step
            even_num = step * (param_b - step) * x_val / ((qam + two_m) * (param_a + two_m))
            coeff_d = 1.0 + even_num * coeff_d
            if abs(coeff_d) < cls.CONTINUED_FRACTION_TINY:
                coeff_d = cls.CONTINUED_FRACTION_TINY
            coeff_c = 1.0 + even_num / coeff_c
            if abs(coeff_c) < cls.CONTINUED_FRACTION_TINY:
                coeff_c = cls.CONTINUED_FRACTION_TINY
            coeff_d = 1.0 / coeff_d
            result *= coeff_d * coeff_c

            odd_num = (
                -(param_a + step)
                * (qab + step)
                * x_val
                / ((param_a + two_m) * (qap + two_m))
            )
            coeff_d = 1.0 + odd_num * coeff_d
            if abs(coeff_d) < cls.CONTINUED_FRACTION_TINY:
                coeff_d = cls.CONTINUED_FRACTION_TINY
            coeff_c = 1.0 + odd_num / coeff_c
            if abs(coeff_c) < cls.CONTINUED_FRACTION_TINY:
                coeff_c = cls.CONTINUED_FRACTION_TINY
            coeff_d = 1.0 / coeff_d
            delta = coeff_d * coeff_c
            result *= delta
            if abs(delta - 1.0) < cls.CONTINUED_FRACTION_EPS:
                break
        return result

    @classmethod
    def regularized_incomplete_beta(
        cls,
        param_a: float,
        param_b: float,
        x_val: float,
    ) -> float:
        """Compute the regularized incomplete beta function I_x(a, b) in pure stdlib.

        Args:
            param_a: Positive first Beta shape parameter a > 0.
            param_b: Positive second Beta shape parameter b > 0.
            x_val: Evaluation point in [0.0, 1.0].

        Returns:
            Regularized incomplete beta value I_x(a, b) in [0.0, 1.0].

        Raises:
            ValueError: If shape parameters are non-positive or ``x_val`` is out of [0, 1].
        """
        RangeValidator.require_finite_float(
            param_a, "param_a", minimum=0.0, is_strict_min=True
        )
        RangeValidator.require_finite_float(
            param_b, "param_b", minimum=0.0, is_strict_min=True
        )
        RangeValidator.require_finite_float(x_val, "x_val", minimum=0.0, maximum=1.0)

        if x_val == 0.0:
            return 0.0
        if x_val == 1.0:
            return 1.0

        log_prefix = (
            math.lgamma(param_a + param_b)
            - math.lgamma(param_a)
            - math.lgamma(param_b)
            + param_a * math.log(x_val)
            + param_b * math.log(1.0 - x_val)
        )
        prefix = math.exp(log_prefix)
        threshold = (param_a + 1.0) / (param_a + param_b + 2.0)
        if x_val < threshold:
            val = prefix * cls._beta_continued_fraction(param_a, param_b, x_val) / param_a
            return max(0.0, min(1.0, val))
        val = (
            1.0
            - prefix
            * cls._beta_continued_fraction(param_b, param_a, 1.0 - x_val)
            / param_b
        )
        return max(0.0, min(1.0, val))

    @classmethod
    def student_t_two_sided_p_value(
        cls,
        t_statistic: float,
        degrees_of_freedom: int,
    ) -> float:
        """Compute the exact two-sided Student-t p-value via incomplete beta.

        Args:
            t_statistic: Observed Student-t test statistic.
            degrees_of_freedom: Positive integer degrees of freedom nu >= 1.

        Returns:
            Two-sided p-value in [0.0, 1.0].

        Raises:
            ValueError: If ``t_statistic`` is non-finite or ``degrees_of_freedom < 1``.
        """
        RangeValidator.require_finite_float(t_statistic, "t_statistic")
        RangeValidator.require_positive_int(
            degrees_of_freedom, "degrees_of_freedom", minimum=1
        )
        x_val = degrees_of_freedom / (degrees_of_freedom + t_statistic * t_statistic)
        return cls.regularized_incomplete_beta(0.5 * degrees_of_freedom, 0.5, x_val)

    @classmethod
    def paired_t_test(
        cls,
        values: Sequence[float],
        reference_values: Sequence[float],
    ) -> PairedComparisonStats:
        """Run a paired Student-t test comparing ``values - reference_values`` against zero.

        Args:
            values: Per-seed measurements for the candidate architecture.
            reference_values: Per-seed measurements for the paired baseline architecture.

        Returns:
            PairedComparisonStats containing mean delta, sample SD, t-stat, and p-value.

        Raises:
            ValueError: If sequences differ in length or contain fewer than two paired seeds.
        """
        if len(values) != len(reference_values):
            raise ValueError(
                f"Paired series lengths differ: {len(values)} != {len(reference_values)}."
            )
        if len(values) < 2:
            raise ValueError("Paired t-test requires at least two matched observations.")

        deltas = [float(val) - float(ref) for val, ref in zip(values, reference_values)]
        mean_delta = cls.mean(deltas)
        sd_delta = cls.sample_std(deltas, ddof=1)
        se_delta = sd_delta / math.sqrt(len(deltas))
        if se_delta <= cls.ZERO_SE_FLOOR and mean_delta == 0.0:
            t_stat = 0.0
        else:
            t_stat = mean_delta / max(se_delta, cls.ZERO_SE_FLOOR)
        df = len(deltas) - 1
        p_val = cls.student_t_two_sided_p_value(t_stat, df)
        return PairedComparisonStats(
            mean_delta=mean_delta,
            sd_delta=sd_delta,
            t_statistic=t_stat,
            p_value=p_val,
            degrees_of_freedom=df,
        )

    @staticmethod
    def two_proportion_z_test(
        hits_a_rate: float,
        hits_b_rate: float,
        sample_size: int,
        is_percentage: bool = False,
    ) -> TwoProportionZTestResult:
        """Run a pooled two-sided two-proportion z-test on equal-size evaluations.

        Args:
            hits_a_rate: Accuracy/hit rate for system A (in [0, 1] or [0, 100]).
            hits_b_rate: Accuracy/hit rate for system B (in [0, 1] or [0, 100]).
            sample_size: Number of evaluated examples per system (N >= 1).
            is_percentage: Set True when inputs are expressed on a 0..100 percentage scale.

        Returns:
            TwoProportionZTestResult with pooled two-sided z-statistic and p-value.

        Raises:
            ValueError: If rates are outside valid bounds or ``sample_size < 1``.
        """
        RangeValidator.require_positive_int(sample_size, "sample_size", minimum=1)
        max_bound = 100.0 if is_percentage else 1.0
        RangeValidator.require_finite_float(
            hits_a_rate, "hits_a_rate", minimum=0.0, maximum=max_bound
        )
        RangeValidator.require_finite_float(
            hits_b_rate, "hits_b_rate", minimum=0.0, maximum=max_bound
        )
        scale = 100.0 if is_percentage else 1.0
        rate_a = float(hits_a_rate) / scale
        rate_b = float(hits_b_rate) / scale
        pooled = 0.5 * (rate_a + rate_b)
        variance = pooled * (1.0 - pooled) * (2.0 / sample_size)
        if variance <= 0.0:
            z_stat = 0.0
            p_val = 1.0
        else:
            z_stat = (rate_a - rate_b) / math.sqrt(variance)
            p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
        return TwoProportionZTestResult(
            rate_a=rate_a,
            rate_b=rate_b,
            sample_size=sample_size,
            z_statistic=z_stat,
            p_value=p_val,
        )


class BenchmarkArchiveReader:
    """Boundary reader and schema validator for SCHR experiment JSON archives."""

    EXPECTED_SCHEMA_NAME: str = "schr_benchmark_summary"
    EXPECTED_FOLLOWUP_SCHEMA_NAME: str = "schr_followup_summary"
    DEFAULT_SEEDS: tuple[str, ...] = ("42", "137", "2026")
    DEFAULT_VOCAB_SIZE: int = 50304

    FOLLOWUP_TIER_DIMENSIONS: dict[str, tuple[int, int, int]] = {
        "small_14M": (384, 8, 6),
        "medium_38M": (512, 12, 8),
        "large_85M_gpt2small": (768, 12, 12),
    }

    ARCHIVE_FLOPS_COLUMN_MAP: dict[str, RoutingArchitecture] = {
        "rope_mhsa_MFLOPs": RoutingArchitecture.PAIRWISE_ROPE,
        "hybrid_schr_cp_MFLOPs": RoutingArchitecture.HYBRID_SCHR_CP,
        "hybrid_schr_simplicial_MFLOPs": RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
        "pure_schr_simplicial_MFLOPs": RoutingArchitecture.PURE_SCHR_SIMPLICIAL,
    }

    @staticmethod
    def _require_mapping(value: object, context: str) -> dict[str, object]:
        """Narrow an untrusted JSON object to a string-keyed dictionary."""
        if not isinstance(value, dict):
            raise SchemaValidationError(f"{context} must be a JSON object.")
        narrowed: dict[str, object] = {}
        for raw_key, raw_item in value.items():
            if not isinstance(raw_key, str):
                raise SchemaValidationError(f"{context} contains non-string key {raw_key!r}.")
            narrowed[raw_key] = raw_item
        return narrowed

    @staticmethod
    def _require_str(value: object, context: str) -> str:
        """Narrow an untrusted JSON value to a non-empty string."""
        if not isinstance(value, str) or not value.strip():
            raise SchemaValidationError(f"{context} must be a non-empty string.")
        return value

    @staticmethod
    def _require_int(value: object, context: str) -> int:
        """Narrow an untrusted JSON value to an integer (rejecting booleans)."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaValidationError(f"{context} must be an integer.")
        return value

    @staticmethod
    def _require_float(value: object, context: str) -> float:
        """Narrow an untrusted JSON number to a finite float."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaValidationError(f"{context} must be numeric.")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise SchemaValidationError(f"{context} must be finite.")
        return numeric

    @classmethod
    def _read_json_mapping(cls, archive_path: Path | str, context: str) -> dict[str, object]:
        """Read and decode a JSON file into a string-keyed dictionary."""
        resolved = Path(archive_path)
        if not resolved.exists():
            raise SchemaValidationError(f"Benchmark archive does not exist: {resolved}")
        try:
            decoded: object = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SchemaValidationError(
                f"Failed to read valid JSON from {resolved}: {exc}"
            ) from exc
        return cls._require_mapping(decoded, context)

    @classmethod
    def load_validated_archive(cls, archive_path: Path | str) -> dict[str, object]:
        """Load and schema-validate the master benchmark JSON archive.

        Args:
            archive_path: Filesystem path to the benchmark summary JSON file.

        Returns:
            Validated top-level dictionary keyed by archive section names.

        Raises:
            SchemaValidationError: If the file cannot be parsed or lacks the expected
                ``schema_name`` header or required top-level sections.
        """
        root = cls._read_json_mapping(archive_path, "archive root")
        schema_name = root.get("schema_name")
        if schema_name != cls.EXPECTED_SCHEMA_NAME:
            raise SchemaValidationError(
                f"Unsupported archive schema_name {schema_name!r}; "
                f"expected {cls.EXPECTED_SCHEMA_NAME!r}."
            )

        required_sections = (
            "cell2_3seed_baselines",
            "cell3_ablation_20grid",
            "cell5_controls_systems_reasoning",
            "cell6_schr_simplicial_3seed",
            "cell7_scaling_and_ood",
        )
        for section in required_sections:
            if section not in root:
                raise SchemaValidationError(f"Missing required archive section {section!r}.")
            cls._require_mapping(root[section], f"archive[{section!r}]")
        return root

    @classmethod
    def load_validated_followup_archive(cls, archive_path: Path | str) -> dict[str, object]:
        """Load and schema-validate the follow-up master summary JSON archive.

        Args:
            archive_path: Filesystem path to ``schr_followup_master_summary_a100.json``.

        Returns:
            Validated top-level follow-up dictionary.

        Raises:
            SchemaValidationError: If parsing fails, ``schema_name`` differs from
                ``schr_followup_summary``, or required sections are absent.
        """
        root = cls._read_json_mapping(archive_path, "followup archive root")
        schema_name = root.get("schema_name")
        if schema_name != cls.EXPECTED_FOLLOWUP_SCHEMA_NAME:
            raise SchemaValidationError(
                f"Unsupported follow-up schema_name {schema_name!r}; "
                f"expected {cls.EXPECTED_FOLLOWUP_SCHEMA_NAME!r}."
            )
        required_sections = (
            "vulnerability_1_systems_compiled",
            "vulnerability_2_scaling_controls",
            "vulnerability_3_pricing_ablation",
        )
        for section in required_sections:
            if section not in root:
                raise SchemaValidationError(
                    f"Missing required follow-up section {section!r}."
                )
            cls._require_mapping(root[section], f"followup[{section!r}]")
        return root

    @classmethod
    def _extract_seed_metrics(
        cls,
        root: dict[str, object],
        architecture: RoutingArchitecture,
        seed_key: str,
    ) -> tuple[float, dict[str, object]]:
        """Retrieve (xor_acc, lm_metrics_mapping) for one architecture and seed."""
        raw_arch = architecture.value

        if architecture in (
            RoutingArchitecture.PAIRWISE_ROPE,
            RoutingArchitecture.DILATED_WINDOW,
            RoutingArchitecture.HYBRID_SCHR_CP,
            RoutingArchitecture.PURE_SCHR_CP,
        ):
            baselines = cls._require_mapping(
                root["cell2_3seed_baselines"], "cell2_3seed_baselines"
            )
            seed_block = cls._require_mapping(
                baselines.get(seed_key), f"cell2_3seed_baselines[{seed_key!r}]"
            )
            parity_map = cls._require_mapping(
                seed_block.get("parity"), f"cell2[{seed_key}].parity"
            )
            lm_map = cls._require_mapping(seed_block.get("lm"), f"cell2[{seed_key}].lm")
            xor_acc = cls._require_float(
                parity_map.get(raw_arch), f"cell2[{seed_key}].parity[{raw_arch}]"
            )
            lm_entry = cls._require_mapping(
                lm_map.get(raw_arch), f"cell2[{seed_key}].lm[{raw_arch}]"
            )
            return xor_acc, lm_entry

        if architecture in (
            RoutingArchitecture.HYBRID_DILATED,
            RoutingArchitecture.HYBRID_UNPRICED_SPHERICAL,
        ):
            controls = cls._require_mapping(
                root["cell5_controls_systems_reasoning"], "cell5_controls_systems_reasoning"
            )
            parity_seeds = cls._require_mapping(
                controls.get("hybrid_controls_parity"), "cell5.hybrid_controls_parity"
            )
            lm_seeds = cls._require_mapping(
                controls.get("hybrid_controls_lm"), "cell5.hybrid_controls_lm"
            )
            parity_seed = cls._require_mapping(
                parity_seeds.get(seed_key), f"cell5.parity[{seed_key}]"
            )
            parity_entry = cls._require_mapping(
                parity_seed.get(raw_arch), f"cell5.parity[{seed_key}][{raw_arch}]"
            )
            xor_acc = cls._require_float(
                parity_entry.get("final_acc"),
                f"cell5.parity[{seed_key}][{raw_arch}].final_acc",
            )
            lm_seed = cls._require_mapping(
                lm_seeds.get(seed_key), f"cell5.lm[{seed_key}]"
            )
            lm_entry = cls._require_mapping(
                lm_seed.get(raw_arch), f"cell5.lm[{seed_key}][{raw_arch}]"
            )
            return xor_acc, lm_entry

        simplicial_section = cls._require_mapping(
            root["cell6_schr_simplicial_3seed"], "cell6_schr_simplicial_3seed"
        )
        seeds_map = cls._require_mapping(
            simplicial_section.get("seeds"), "cell6.seeds"
        )
        seed_block = cls._require_mapping(seeds_map.get(seed_key), f"cell6.seeds[{seed_key}]")
        parity_map = cls._require_mapping(
            seed_block.get("parity"), f"cell6.seeds[{seed_key}].parity"
        )
        parity_entry = cls._require_mapping(
            parity_map.get(raw_arch), f"cell6.parity[{seed_key}][{raw_arch}]"
        )
        xor_acc = cls._require_float(
            parity_entry.get("final_acc"),
            f"cell6.parity[{seed_key}][{raw_arch}].final_acc",
        )
        lm_map = cls._require_mapping(seed_block.get("lm"), f"cell6.seeds[{seed_key}].lm")
        lm_entry = cls._require_mapping(
            lm_map.get(raw_arch), f"cell6.lm[{seed_key}][{raw_arch}]"
        )
        return xor_acc, lm_entry

    @classmethod
    def summarize_main_track(
        cls,
        archive_path: Path | str,
        seeds: Sequence[str] | None = None,
    ) -> tuple[ArchitectureSummaryRecord, ...]:
        """Aggregate 3-seed main-track statistics and paired t-tests vs pairwise RoPE.

        Args:
            archive_path: Path to the validated ``schr_benchmark_summary`` archive.
            seeds: Optional sequence of string seed identifiers (defaults to 42, 137, 2026).

        Returns:
            Ordered tuple of eight ArchitectureSummaryRecord instances.

        Raises:
            SchemaValidationError: If any architecture, seed, or metric fails validation.
        """
        root = cls.load_validated_archive(archive_path)
        seed_keys = tuple(seeds) if seeds is not None else cls.DEFAULT_SEEDS
        if len(seed_keys) < 2:
            raise SchemaValidationError("Main-track paired summary requires at least 2 seeds.")

        baseline_nlls: list[float] = []
        for seed_key in seed_keys:
            _, baseline_lm = cls._extract_seed_metrics(
                root, RoutingArchitecture.PAIRWISE_ROPE, seed_key
            )
            baseline_nlls.append(
                cls._require_float(
                    baseline_lm.get("final_nll"),
                    f"baseline[{seed_key}].final_nll",
                )
            )

        records: list[ArchitectureSummaryRecord] = []
        for architecture in RoutingArchitecture.main_track_architectures():
            xor_vals: list[float] = []
            nll_vals: list[float] = []
            ppl_vals: list[float] = []
            hull_vals: list[float] = []
            wire_vals: list[float] = []
            tps_vals: list[float] = []
            non_emb_ref: int | None = None
            total_params_ref: int | None = None

            for seed_key in seed_keys:
                xor_acc, lm_entry = cls._extract_seed_metrics(root, architecture, seed_key)
                non_emb = cls._require_int(
                    lm_entry.get("non_emb_params"),
                    f"{architecture}[{seed_key}].non_emb_params",
                )
                if non_emb_ref is None:
                    non_emb_ref = non_emb
                elif non_emb != non_emb_ref:
                    raise SchemaValidationError(
                        f"{architecture} non_emb_params mismatch across seeds: "
                        f"{non_emb} != {non_emb_ref}."
                    )

                raw_total = lm_entry.get("total_params")
                if raw_total is not None:
                    tot_val = cls._require_int(
                        raw_total, f"{architecture}[{seed_key}].total_params"
                    )
                    if total_params_ref is None:
                        total_params_ref = tot_val

                xor_vals.append(xor_acc)
                nll_vals.append(
                    cls._require_float(
                        lm_entry.get("final_nll"), f"{architecture}[{seed_key}].final_nll"
                    )
                )
                ppl_vals.append(
                    cls._require_float(
                        lm_entry.get("final_ppl"), f"{architecture}[{seed_key}].final_ppl"
                    )
                )
                hull_vals.append(
                    cls._require_float(
                        lm_entry.get("hull_cost"), f"{architecture}[{seed_key}].hull_cost"
                    )
                )
                wire_vals.append(
                    cls._require_float(
                        lm_entry.get("final_wire_ratio"),
                        f"{architecture}[{seed_key}].final_wire_ratio",
                    )
                )
                tps_vals.append(
                    cls._require_float(
                        lm_entry.get("tok_per_sec"), f"{architecture}[{seed_key}].tok_per_sec"
                    )
                )

            if non_emb_ref is None:
                raise SchemaValidationError(f"No seed records found for {architecture}.")
            paired_delta: float | None = None
            paired_t: float | None = None
            paired_p: float | None = None
            if architecture != RoutingArchitecture.PAIRWISE_ROPE:
                paired = PairedExperimentEvaluator.paired_t_test(nll_vals, baseline_nlls)
                paired_delta = paired.mean_delta
                paired_t = paired.t_statistic
                paired_p = paired.p_value

            records.append(
                ArchitectureSummaryRecord(
                    architecture=architecture,
                    non_emb_params=non_emb_ref,
                    total_params=total_params_ref,
                    seed_count=len(seed_keys),
                    xor_acc_mean=PairedExperimentEvaluator.mean(xor_vals),
                    xor_acc_sd=PairedExperimentEvaluator.sample_std(xor_vals, ddof=1),
                    val_nll_mean=PairedExperimentEvaluator.mean(nll_vals),
                    val_nll_sd=PairedExperimentEvaluator.sample_std(nll_vals, ddof=1),
                    val_ppl_mean=PairedExperimentEvaluator.mean(ppl_vals),
                    val_ppl_sd=PairedExperimentEvaluator.sample_std(ppl_vals, ddof=1),
                    hull_cost_mean=PairedExperimentEvaluator.mean(hull_vals),
                    wire_ratio_mean=PairedExperimentEvaluator.mean(wire_vals),
                    paired_delta_nll=paired_delta,
                    paired_t_stat=paired_t,
                    paired_p_value=paired_p,
                    tok_per_sec_mean=PairedExperimentEvaluator.mean(tps_vals),
                )
            )
        return tuple(records)

    @classmethod
    def load_scaling_evaluations(
        cls,
        archive_path: Path | str,
    ) -> tuple[ScalingEvaluationRecord, ...]:
        """Parse and validate the 3-tier scaling law and zero-shot OOD records.

        Args:
            archive_path: Path to the validated ``schr_benchmark_summary`` archive.

        Returns:
            Ordered tuple of ScalingEvaluationRecord entries across all tiers and models.

        Raises:
            SchemaValidationError: If tier metadata, model metrics, or OOD fields are invalid.
        """
        root = cls.load_validated_archive(archive_path)
        scaling_root = cls._require_mapping(
            root["cell7_scaling_and_ood"], "cell7_scaling_and_ood"
        )
        records: list[ScalingEvaluationRecord] = []

        for tier_key, raw_tier in scaling_root.items():
            tier_map = cls._require_mapping(raw_tier, f"cell7[{tier_key}]")
            meta_map = cls._require_mapping(tier_map.get("meta"), f"cell7[{tier_key}].meta")
            models_map = cls._require_mapping(
                tier_map.get("models"), f"cell7[{tier_key}].models"
            )
            d_model = cls._require_int(
                meta_map.get("d_model"), f"cell7[{tier_key}].meta.d_model"
            )
            n_layers = cls._require_int(
                meta_map.get("n_layers"), f"cell7[{tier_key}].meta.n_layers"
            )
            n_heads = cls._require_int(
                meta_map.get("n_heads"), f"cell7[{tier_key}].meta.n_heads"
            )

            for raw_arch, raw_model in models_map.items():
                architecture = RoutingArchitecture.from_name(raw_arch)
                model_map = cls._require_mapping(
                    raw_model, f"cell7[{tier_key}].models[{raw_arch}]"
                )
                non_emb = cls._require_int(
                    model_map.get("non_emb_params"),
                    f"cell7[{tier_key}][{raw_arch}].non_emb_params",
                )
                total_params = cls._require_int(
                    model_map.get("total_params"),
                    f"cell7[{tier_key}][{raw_arch}].total_params",
                )
                final_nll = cls._require_float(
                    model_map.get("final_nll"),
                    f"cell7[{tier_key}][{raw_arch}].final_nll",
                )
                final_ppl = cls._require_float(
                    model_map.get("final_ppl"),
                    f"cell7[{tier_key}][{raw_arch}].final_ppl",
                )
                hull_cost = cls._require_float(
                    model_map.get("hull_cost"),
                    f"cell7[{tier_key}][{raw_arch}].hull_cost",
                )
                wire_ratio = cls._require_float(
                    model_map.get("final_wire_ratio"),
                    f"cell7[{tier_key}][{raw_arch}].final_wire_ratio",
                )
                tok_per_sec = cls._require_float(
                    model_map.get("tok_per_sec"),
                    f"cell7[{tier_key}][{raw_arch}].tok_per_sec",
                )

                raw_ood = model_map.get("ood")
                has_ood_eval = raw_ood is not None
                wikitext_nll: float | None = None
                wikitext_ppl: float | None = None
                cloze_acc: float | None = None
                cloze_word_ppl: float | None = None
                extrap_first_half_nll: float | None = None
                extrap_second_half_nll: float | None = None

                if has_ood_eval:
                    ood_map = cls._require_mapping(
                        raw_ood, f"cell7[{tier_key}][{raw_arch}].ood"
                    )
                    wikitext_nll = cls._require_float(
                        ood_map.get("wikitext_nll"),
                        f"cell7[{tier_key}][{raw_arch}].ood.wikitext_nll",
                    )
                    wikitext_ppl = cls._require_float(
                        ood_map.get("wikitext_ppl"),
                        f"cell7[{tier_key}][{raw_arch}].ood.wikitext_ppl",
                    )
                    cloze_acc = cls._require_float(
                        ood_map.get("cloze_acc"),
                        f"cell7[{tier_key}][{raw_arch}].ood.cloze_acc",
                    )
                    cloze_word_ppl = cls._require_float(
                        ood_map.get("cloze_word_ppl"),
                        f"cell7[{tier_key}][{raw_arch}].ood.cloze_word_ppl",
                    )
                    extrap_first_half_nll = cls._require_float(
                        ood_map.get("extrap_first_half_nll"),
                        f"cell7[{tier_key}][{raw_arch}].ood.extrap_first_half_nll",
                    )
                    extrap_second_half_nll = cls._require_float(
                        ood_map.get("extrap_second_half_nll"),
                        f"cell7[{tier_key}][{raw_arch}].ood.extrap_second_half_nll",
                    )

                records.append(
                    ScalingEvaluationRecord(
                        tier=tier_key,
                        architecture=architecture,
                        d_model=d_model,
                        n_layers=n_layers,
                        n_heads=n_heads,
                        non_emb_params=non_emb,
                        total_params=total_params,
                        final_nll=final_nll,
                        final_ppl=final_ppl,
                        hull_cost=hull_cost,
                        final_wire_ratio=wire_ratio,
                        tok_per_sec=tok_per_sec,
                        has_ood_eval=has_ood_eval,
                        wikitext_nll=wikitext_nll,
                        wikitext_ppl=wikitext_ppl,
                        cloze_acc=cloze_acc,
                        cloze_word_ppl=cloze_word_ppl,
                        extrap_first_half_nll=extrap_first_half_nll,
                        extrap_second_half_nll=extrap_second_half_nll,
                    )
                )
        return tuple(records)

    @classmethod
    def load_systems_flops_table(
        cls,
        archive_path: Path | str,
    ) -> dict[int, dict[RoutingArchitecture, float]]:
        """Load the recorded theoretical MFLOPs/token scaling table by sequence length.

        Args:
            archive_path: Path to the validated ``schr_benchmark_summary`` archive.

        Returns:
            Mapping from sequence length N to ``{RoutingArchitecture: MFLOPs_per_token}``.

        Raises:
            SchemaValidationError: If sequence length keys or MFLOP entries are malformed.
        """
        root = cls.load_validated_archive(archive_path)
        controls = cls._require_mapping(
            root["cell5_controls_systems_reasoning"], "cell5_controls_systems_reasoning"
        )
        systems = cls._require_mapping(controls.get("systems"), "cell5.systems")
        flops_root = cls._require_mapping(
            systems.get("flops_per_token_scaling"), "cell5.systems.flops_per_token_scaling"
        )

        parsed: dict[int, dict[RoutingArchitecture, float]] = {}
        for raw_seq_len, raw_row in flops_root.items():
            try:
                seq_len = int(raw_seq_len)
            except ValueError as exc:
                raise SchemaValidationError(
                    f"Invalid sequence length key {raw_seq_len!r} in FLOPs scaling."
                ) from exc
            row_map = cls._require_mapping(raw_row, f"flops_per_token_scaling[{raw_seq_len}]")
            arch_row: dict[RoutingArchitecture, float] = {}
            for col_name, architecture in cls.ARCHIVE_FLOPS_COLUMN_MAP.items():
                arch_row[architecture] = cls._require_float(
                    row_map.get(col_name),
                    f"flops_per_token_scaling[{raw_seq_len}][{col_name}]",
                )
            parsed[seq_len] = arch_row
        return parsed

    @classmethod
    def load_ablation_entry_count(cls, archive_path: Path | str) -> int:
        """Validate the 20-cell (k, tau, m) ablation grid and return its entry count.

        Args:
            archive_path: Path to the validated ``schr_benchmark_summary`` archive.

        Returns:
            Number of validated ablation grid configurations.

        Raises:
            SchemaValidationError: If any ablation cell lacks required numeric metrics.
        """
        root = cls.load_validated_archive(archive_path)
        ablation = cls._require_mapping(root["cell3_ablation_20grid"], "cell3_ablation_20grid")
        for cell_key, raw_cell in ablation.items():
            cell_map = cls._require_mapping(raw_cell, f"cell3[{cell_key}]")
            cls._require_int(cell_map.get("arity"), f"cell3[{cell_key}].arity")
            cls._require_int(cell_map.get("place_dim"), f"cell3[{cell_key}].place_dim")
            cls._require_float(cell_map.get("val_nll"), f"cell3[{cell_key}].val_nll")
            cls._require_float(cell_map.get("wire_ratio"), f"cell3[{cell_key}].wire_ratio")
        return len(ablation)

    @classmethod
    def load_followup_systems_records(
        cls,
        archive_path: Path | str,
    ) -> tuple[CompiledSystemsRecord, ...]:
        """Load apples-to-apples eager vs torch.compile systems sweep records.

        Args:
            archive_path: Path to the validated ``schr_followup_summary`` archive.

        Returns:
            Ordered tuple of CompiledSystemsRecord entries (throughput in tokens/second,
            step latency in milliseconds/step, and peak VRAM in GB).

        Raises:
            SchemaValidationError: If sequence keys, architectures, or timings are invalid.
        """
        root = cls.load_validated_followup_archive(archive_path)
        systems_root = cls._require_mapping(
            root["vulnerability_1_systems_compiled"],
            "vulnerability_1_systems_compiled",
        )

        seq_entries: list[tuple[int, str, object]] = []
        for raw_seq, raw_archs in systems_root.items():
            try:
                seq_len = int(raw_seq)
            except ValueError as exc:
                raise SchemaValidationError(
                    f"Invalid sequence length key {raw_seq!r} in follow-up systems."
                ) from exc
            if seq_len < 1:
                raise SchemaValidationError(
                    f"Sequence length must be >= 1, got {seq_len}."
                )
            seq_entries.append((seq_len, raw_seq, raw_archs))
        seq_entries.sort()

        records: list[CompiledSystemsRecord] = []
        for seq_len, raw_seq, raw_archs in seq_entries:
            arch_map = cls._require_mapping(
                raw_archs, f"vulnerability_1_systems_compiled[{raw_seq}]"
            )
            for raw_arch, raw_metrics in arch_map.items():
                architecture = RoutingArchitecture.from_name(raw_arch)
                ctx = f"vulnerability_1_systems_compiled[{raw_seq}][{raw_arch}]"
                metrics = cls._require_mapping(raw_metrics, ctx)
                eager_tps = cls._require_float(
                    metrics.get("eager_tok_per_sec"), f"{ctx}.eager_tok_per_sec"
                )
                compiled_tps = cls._require_float(
                    metrics.get("compiled_tok_per_sec"), f"{ctx}.compiled_tok_per_sec"
                )
                compiled_ms = cls._require_float(
                    metrics.get("compiled_ms_per_step"), f"{ctx}.compiled_ms_per_step"
                )
                peak_vram = cls._require_float(
                    metrics.get("compiled_peak_vram_gb"), f"{ctx}.compiled_peak_vram_gb"
                )
                speedup = cls._require_float(
                    metrics.get("compiled_speedup"), f"{ctx}.compiled_speedup"
                )
                rel_pct = cls._require_float(
                    metrics.get("rel_vs_compiled_rope_pct"),
                    f"{ctx}.rel_vs_compiled_rope_pct",
                )
                raw_batch = metrics.get("batch_size")
                if raw_batch is not None:
                    batch_size = cls._require_int(raw_batch, f"{ctx}.batch_size")
                else:
                    inferred_tokens = (compiled_tps * compiled_ms) / 1000.0
                    batch_size = max(1, round(inferred_tokens / seq_len))

                records.append(
                    CompiledSystemsRecord(
                        seq_len=seq_len,
                        batch_size=batch_size,
                        architecture=architecture,
                        eager_tok_per_sec=eager_tps,
                        compiled_tok_per_sec=compiled_tps,
                        compiled_ms_per_step=compiled_ms,
                        compiled_peak_vram_gb=peak_vram,
                        compiled_speedup=speedup,
                        rel_vs_compiled_rope_pct=rel_pct,
                    )
                )
        return tuple(records)

    @classmethod
    def load_followup_scaling_controls(
        cls,
        archive_path: Path | str,
    ) -> tuple[ScalingEvaluationRecord, ...]:
        """Parse and validate multi-scale follow-up local-window and scaling control records.

        Args:
            archive_path: Path to the validated ``schr_followup_summary`` archive.

        Returns:
            Ordered tuple of ScalingEvaluationRecord entries across follow-up tiers.

        Raises:
            SchemaValidationError: If tier identifiers, architectures, or metrics are invalid.
        """
        root = cls.load_validated_followup_archive(archive_path)
        scaling_root = cls._require_mapping(
            root["vulnerability_2_scaling_controls"],
            "vulnerability_2_scaling_controls",
        )
        records: list[ScalingEvaluationRecord] = []

        for tier_key, raw_tier in scaling_root.items():
            tier_map = cls._require_mapping(
                raw_tier, f"vulnerability_2_scaling_controls[{tier_key}]"
            )
            if "meta" in tier_map and "models" in tier_map:
                meta_map = cls._require_mapping(
                    tier_map.get("meta"),
                    f"vulnerability_2_scaling_controls[{tier_key}].meta",
                )
                d_model = cls._require_int(meta_map.get("d_model"), f"{tier_key}.d_model")
                n_layers = cls._require_int(meta_map.get("n_layers"), f"{tier_key}.n_layers")
                n_heads = cls._require_int(meta_map.get("n_heads"), f"{tier_key}.n_heads")
                models_map = cls._require_mapping(
                    tier_map.get("models"),
                    f"vulnerability_2_scaling_controls[{tier_key}].models",
                )
            else:
                if tier_key not in cls.FOLLOWUP_TIER_DIMENSIONS:
                    raise SchemaValidationError(
                        f"Unknown follow-up scaling tier {tier_key!r}."
                    )
                d_model, n_layers, n_heads = cls.FOLLOWUP_TIER_DIMENSIONS[tier_key]
                models_map = tier_map

            for raw_arch, raw_model in models_map.items():
                architecture = RoutingArchitecture.from_name(raw_arch)
                ctx = f"vulnerability_2_scaling_controls[{tier_key}][{raw_arch}]"
                model_map = cls._require_mapping(raw_model, ctx)
                non_emb = cls._require_int(
                    model_map.get("non_emb_params"), f"{ctx}.non_emb_params"
                )
                raw_total = model_map.get("total_params")
                total_params = (
                    cls._require_int(raw_total, f"{ctx}.total_params")
                    if raw_total is not None
                    else non_emb + cls.DEFAULT_VOCAB_SIZE * d_model
                )
                final_nll = cls._require_float(
                    model_map.get("final_nll"), f"{ctx}.final_nll"
                )
                final_ppl = cls._require_float(
                    model_map.get("final_ppl"), f"{ctx}.final_ppl"
                )
                hull_cost = (
                    cls._require_float(model_map["hull_cost"], f"{ctx}.hull_cost")
                    if model_map.get("hull_cost") is not None
                    else None
                )
                wire_ratio = (
                    cls._require_float(
                        model_map["final_wire_ratio"], f"{ctx}.final_wire_ratio"
                    )
                    if model_map.get("final_wire_ratio") is not None
                    else None
                )
                tok_per_sec = (
                    cls._require_float(model_map["tok_per_sec"], f"{ctx}.tok_per_sec")
                    if model_map.get("tok_per_sec") is not None
                    else None
                )

                ood_source = (
                    cls._require_mapping(model_map["ood"], f"{ctx}.ood")
                    if model_map.get("ood") is not None
                    else model_map
                )
                wikitext_nll = (
                    cls._require_float(ood_source["wikitext_nll"], f"{ctx}.wikitext_nll")
                    if ood_source.get("wikitext_nll") is not None
                    else None
                )
                wikitext_ppl = (
                    cls._require_float(ood_source["wikitext_ppl"], f"{ctx}.wikitext_ppl")
                    if ood_source.get("wikitext_ppl") is not None
                    else None
                )
                cloze_acc = (
                    cls._require_float(ood_source["cloze_acc"], f"{ctx}.cloze_acc")
                    if ood_source.get("cloze_acc") is not None
                    else None
                )
                cloze_word_ppl = (
                    cls._require_float(
                        ood_source["cloze_word_ppl"], f"{ctx}.cloze_word_ppl"
                    )
                    if ood_source.get("cloze_word_ppl") is not None
                    else None
                )
                extrap_first_half_nll = (
                    cls._require_float(
                        ood_source["extrap_first_half_nll"],
                        f"{ctx}.extrap_first_half_nll",
                    )
                    if ood_source.get("extrap_first_half_nll") is not None
                    else None
                )
                extrap_second_half_nll = (
                    cls._require_float(
                        ood_source["extrap_second_half_nll"],
                        f"{ctx}.extrap_second_half_nll",
                    )
                    if ood_source.get("extrap_second_half_nll") is not None
                    else None
                )
                has_ood_eval = all(
                    metric is not None
                    for metric in (
                        wikitext_nll,
                        wikitext_ppl,
                        cloze_acc,
                        cloze_word_ppl,
                        extrap_first_half_nll,
                        extrap_second_half_nll,
                    )
                )

                records.append(
                    ScalingEvaluationRecord(
                        tier=tier_key,
                        architecture=architecture,
                        d_model=d_model,
                        n_layers=n_layers,
                        n_heads=n_heads,
                        non_emb_params=non_emb,
                        total_params=total_params,
                        final_nll=final_nll,
                        final_ppl=final_ppl,
                        hull_cost=hull_cost,
                        final_wire_ratio=wire_ratio,
                        tok_per_sec=tok_per_sec,
                        has_ood_eval=has_ood_eval,
                        wikitext_nll=wikitext_nll,
                        wikitext_ppl=wikitext_ppl,
                        cloze_acc=cloze_acc,
                        cloze_word_ppl=cloze_word_ppl,
                        extrap_first_half_nll=extrap_first_half_nll,
                        extrap_second_half_nll=extrap_second_half_nll,
                    )
                )
        return tuple(records)

    @classmethod
    def load_followup_pricing_ablation(
        cls,
        archive_path: Path | str,
    ) -> PricingAblationRecord:
        """Load the 3-seed 38M convex-hull vs exact pairwise pricing ablation record.

        Args:
            archive_path: Path to the validated ``schr_followup_summary`` archive.

        Returns:
            Validated PricingAblationRecord containing NLLs in nats/token, paired t-test
            outputs, compiled throughput in tokens/second, and peak VRAM in GB.

        Raises:
            SchemaValidationError: If summary or microbenchmark fields are missing/invalid.
        """
        root = cls.load_validated_followup_archive(archive_path)
        ablation = cls._require_mapping(
            root["vulnerability_3_pricing_ablation"],
            "vulnerability_3_pricing_ablation",
        )
        summary = cls._require_mapping(
            ablation.get("summary"), "vulnerability_3_pricing_ablation.summary"
        )
        microbench = cls._require_mapping(
            ablation.get("microbench"), "vulnerability_3_pricing_ablation.microbench"
        )
        hull_bench = cls._require_mapping(
            microbench.get("hull"), "vulnerability_3_pricing_ablation.microbench.hull"
        )
        hull_compiled = cls._require_mapping(
            hull_bench.get("compiled"),
            "vulnerability_3_pricing_ablation.microbench.hull.compiled",
        )
        pairwise_bench = cls._require_mapping(
            microbench.get("pairwise"),
            "vulnerability_3_pricing_ablation.microbench.pairwise",
        )
        pairwise_compiled = cls._require_mapping(
            pairwise_bench.get("compiled"),
            "vulnerability_3_pricing_ablation.microbench.pairwise.compiled",
        )

        hull_vram = (
            cls._require_float(
                hull_compiled["peak_vram_gb"],
                "microbench.hull.compiled.peak_vram_gb",
            )
            if hull_compiled.get("peak_vram_gb") is not None
            else None
        )
        pairwise_vram = (
            cls._require_float(
                pairwise_compiled["peak_vram_gb"],
                "microbench.pairwise.compiled.peak_vram_gb",
            )
            if pairwise_compiled.get("peak_vram_gb") is not None
            else None
        )

        return PricingAblationRecord(
            hull_nll_mean=cls._require_float(
                summary.get("hull_nll_mean"), "summary.hull_nll_mean"
            ),
            hull_nll_sd=cls._require_float(
                summary.get("hull_nll_sd"), "summary.hull_nll_sd"
            ),
            pairwise_nll_mean=cls._require_float(
                summary.get("pairwise_nll_mean"), "summary.pairwise_nll_mean"
            ),
            pairwise_nll_sd=cls._require_float(
                summary.get("pairwise_nll_sd"), "summary.pairwise_nll_sd"
            ),
            pairwise_minus_hull_dnll=cls._require_float(
                summary.get("pairwise_minus_hull_dnll"),
                "summary.pairwise_minus_hull_dnll",
            ),
            pairwise_minus_hull_sd=cls._require_float(
                summary.get("pairwise_minus_hull_sd"),
                "summary.pairwise_minus_hull_sd",
            ),
            pairwise_minus_hull_t=cls._require_float(
                summary.get("pairwise_minus_hull_t"),
                "summary.pairwise_minus_hull_t",
            ),
            pairwise_minus_hull_p=cls._require_float(
                summary.get("pairwise_minus_hull_p"),
                "summary.pairwise_minus_hull_p",
            ),
            hull_compiled_tok_per_sec=cls._require_float(
                hull_compiled.get("tok_per_sec"),
                "microbench.hull.compiled.tok_per_sec",
            ),
            pairwise_compiled_tok_per_sec=cls._require_float(
                pairwise_compiled.get("tok_per_sec"),
                "microbench.pairwise.compiled.tok_per_sec",
            ),
            hull_compiled_peak_vram_gb=hull_vram,
            pairwise_compiled_peak_vram_gb=pairwise_vram,
        )
