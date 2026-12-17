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
    PairedComparisonStats,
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
    DEFAULT_SEEDS: tuple[str, ...] = ("42", "137", "2026")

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
        resolved = Path(archive_path)
        if not resolved.exists():
            raise SchemaValidationError(f"Benchmark archive does not exist: {resolved}")
        try:
            decoded: object = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SchemaValidationError(
                f"Failed to read valid JSON from {resolved}: {exc}"
            ) from exc

        root = cls._require_mapping(decoded, "archive root")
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
        for architecture in RoutingArchitecture:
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
