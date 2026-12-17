"""Domain errors, routing architecture enumerations, and validated configuration records."""

from __future__ import annotations

# standard library imports
from dataclasses import dataclass, field
from enum import StrEnum
import math


class SchrError(Exception):
    """Base exception for all Spherical Convex-Hull Routing errors."""


class SchemaValidationError(SchrError, ValueError):
    """Raised when an archive payload fails schema or integrity validation."""


class MissingDependencyError(SchrError, RuntimeError):
    """Raised when an optional runtime dependency such as PyTorch is absent."""


class RangeValidator:
    """Validation primitives shared across immutable configuration dataclasses."""

    @staticmethod
    def require_positive_int(value: int, field_name: str, minimum: int = 1) -> None:
        """Validate that an integer field is not a bool and meets a lower bound.

        Args:
            value: Integer value to check.
            field_name: Name of the validated field for error reporting.
            minimum: Minimum inclusive integer threshold.

        Raises:
            ValueError: If the value is a boolean or smaller than ``minimum``.
        """
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}.")
        if value < minimum:
            raise ValueError(f"{field_name} must be >= {minimum}, got {value}.")

    @staticmethod
    def require_finite_float(
        value: float,
        field_name: str,
        minimum: float | None = None,
        maximum: float | None = None,
        is_strict_min: bool = False,
    ) -> None:
        """Validate that a numeric field is finite and within optional bounds.

        Args:
            value: Floating-point or integer value to validate.
            field_name: Name of the validated field for error reporting.
            minimum: Optional inclusive or strict lower bound.
            maximum: Optional inclusive upper bound.
            is_strict_min: When True, require ``value > minimum`` instead of ``>=``.

        Raises:
            ValueError: If the value is non-numeric, non-finite, or out of range.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field_name} must be numeric, got {type(value).__name__}.")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{field_name} must be finite, got {value}.")
        if minimum is not None:
            if is_strict_min and numeric <= minimum:
                raise ValueError(f"{field_name} must be > {minimum}, got {numeric}.")
            if not is_strict_min and numeric < minimum:
                raise ValueError(f"{field_name} must be >= {minimum}, got {numeric}.")
        if maximum is not None and numeric > maximum:
            raise ValueError(f"{field_name} must be <= {maximum}, got {numeric}.")

    @staticmethod
    def require_non_empty_str(value: str, field_name: str) -> None:
        """Validate that a string field is non-empty after stripping whitespace.

        Args:
            value: String value to validate.
            field_name: Name of the validated field for error reporting.

        Raises:
            ValueError: If the value is not a string or is empty/whitespace.
        """
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")


class RoutingArchitecture(StrEnum):
    """Canonical identifiers for the eight iso-parameter routing architectures."""

    PAIRWISE_ROPE = "rope_mhsa"
    DILATED_WINDOW = "dilated_kway"
    HYBRID_DILATED = "hybrid_dilated_1to3"
    HYBRID_UNPRICED_SPHERICAL = "hybrid_unpriced_1to3"
    HYBRID_SCHR_CP = "hybrid_schr_cp_1to3"
    PURE_SCHR_CP = "pure_schr_cp"
    HYBRID_SCHR_SIMPLICIAL = "hybrid_schr_simplicial_1to3"
    PURE_SCHR_SIMPLICIAL = "pure_schr_simplicial"

    def is_pure_higher_order(self) -> bool:
        """Return True if all transformer layers use higher-order routing.

        Returns:
            True for pure higher-order or dilated all-layer variants.
        """
        return self in (
            RoutingArchitecture.DILATED_WINDOW,
            RoutingArchitecture.PURE_SCHR_CP,
            RoutingArchitecture.PURE_SCHR_SIMPLICIAL,
        )

    def is_hybrid_higher_order(self) -> bool:
        """Return True if the architecture interleaves 1:3 higher-order layers with RoPE.

        Returns:
            True for 1:3 hybrid variants.
        """
        return self in (
            RoutingArchitecture.HYBRID_DILATED,
            RoutingArchitecture.HYBRID_UNPRICED_SPHERICAL,
            RoutingArchitecture.HYBRID_SCHR_CP,
            RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
        )

    def uses_simplicial_spacetime(self) -> bool:
        """Return True if higher-order layers use Cayley role-rotated simplicial routing.

        Returns:
            True for hybrid or pure SCHR-Simplicial spacetime routing.
        """
        return self in (
            RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
            RoutingArchitecture.PURE_SCHR_SIMPLICIAL,
        )

    def uses_fixed_dilated_window(self) -> bool:
        """Return True if higher-order layers select fixed dilated causal offsets.

        Returns:
            True for fixed dilated window controls.
        """
        return self in (
            RoutingArchitecture.DILATED_WINDOW,
            RoutingArchitecture.HYBRID_DILATED,
        )

    def uses_zero_tau_control(self) -> bool:
        """Return True if the architecture freezes hull pricing temperature tau at zero.

        Returns:
            True for dilated and unpriced spherical controls.
        """
        return self in (
            RoutingArchitecture.DILATED_WINDOW,
            RoutingArchitecture.HYBRID_DILATED,
            RoutingArchitecture.HYBRID_UNPRICED_SPHERICAL,
        )

    def display_label(self) -> str:
        """Return a concise human-readable description of the architecture.

        Returns:
            Formatted label suitable for summary tables and reports.
        """
        labels: dict[RoutingArchitecture, str] = {
            RoutingArchitecture.PAIRWISE_ROPE: "RoPE-MHSA (Pairwise Baseline)",
            RoutingArchitecture.DILATED_WINDOW: "Dilated Fixed-Window k-Way (All Layers, tau=0)",
            RoutingArchitecture.HYBRID_DILATED: "Hybrid Dilated Fixed-Window 1:3 (tau=0)",
            RoutingArchitecture.HYBRID_UNPRICED_SPHERICAL: "Hybrid Unpriced Spherical 1:3 (tau=0)",
            RoutingArchitecture.HYBRID_SCHR_CP: "Hybrid SCHR-CP 1:3 (Convex-Hull Priced)",
            RoutingArchitecture.PURE_SCHR_CP: "Pure SCHR-CP (All Layers)",
            RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL: (
                "Hybrid SCHR-Simplicial 1:3 (Role-Rotated Spacetime)"
            ),
            RoutingArchitecture.PURE_SCHR_SIMPLICIAL: (
                "Pure SCHR-Simplicial (All Layers, Role-Rotated Spacetime)"
            ),
        }
        return labels[self]

    @classmethod
    def from_name(cls, raw_name: str) -> RoutingArchitecture:
        """Parse a canonical architecture string into a RoutingArchitecture member.

        Args:
            raw_name: Canonical string value of a routing architecture.

        Returns:
            Matching RoutingArchitecture enum value.

        Raises:
            SchemaValidationError: If ``raw_name`` is not a recognized architecture.
        """
        try:
            return cls(raw_name)
        except ValueError as exc:
            raise SchemaValidationError(
                f"Unknown routing architecture identifier: {raw_name!r}."
            ) from exc


@dataclass(frozen=True, slots=True)
class SphericalRouterConfig:
    """Hyperparameters governing spherical placement and causal k-way routing."""

    arity: int = 4
    place_dim: int = 4
    num_sweeps: int = 4
    causal_window: int = 128
    num_width_dirs: int = 64
    init_tau: float = 0.15
    is_fixed_dilated: bool = False
    is_zero_tau: bool = False
    is_naive_unfold: bool = False
    max_seq_len: int = 4096

    def __post_init__(self) -> None:
        """Validate all spherical router hyperparameters after initialization.

        Raises:
            ValueError: If integer dimensions, window bounds, or temperature are invalid.
        """
        RangeValidator.require_positive_int(self.arity, "arity", minimum=2)
        RangeValidator.require_positive_int(self.place_dim, "place_dim", minimum=2)
        RangeValidator.require_positive_int(self.num_sweeps, "num_sweeps", minimum=1)
        RangeValidator.require_positive_int(self.causal_window, "causal_window", minimum=2)
        RangeValidator.require_positive_int(self.num_width_dirs, "num_width_dirs", minimum=1)
        RangeValidator.require_positive_int(self.max_seq_len, "max_seq_len", minimum=1)
        RangeValidator.require_finite_float(self.init_tau, "init_tau", minimum=0.0)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Iso-parameter Transformer configuration for pairwise and higher-order routing."""

    architecture: RoutingArchitecture = RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL
    vocab_size: int = 50304
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    router: SphericalRouterConfig = field(default_factory=SphericalRouterConfig)
    max_seq_len: int = 4096
    out_classes: int | None = None
    mlp_hidden: int | None = None

    def __post_init__(self) -> None:
        """Validate Transformer structural dimensions and head divisibility invariants.

        Raises:
            ValueError: If architecture, embedding dimensions, or head geometry are invalid.
        """
        if isinstance(self.architecture, str):
            object.__setattr__(
                self,
                "architecture",
                RoutingArchitecture.from_name(self.architecture),
            )
        elif not isinstance(self.architecture, RoutingArchitecture):
            raise ValueError("architecture must be a RoutingArchitecture.")

        RangeValidator.require_positive_int(self.vocab_size, "vocab_size", minimum=1)
        RangeValidator.require_positive_int(self.d_model, "d_model", minimum=2)
        RangeValidator.require_positive_int(self.n_layers, "n_layers", minimum=1)
        RangeValidator.require_positive_int(self.n_heads, "n_heads", minimum=1)
        RangeValidator.require_positive_int(self.max_seq_len, "max_seq_len", minimum=1)

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be even for rotary position embeddings."
            )
        if self.d_model % 2 != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be even for relative-lag rotary embeddings."
            )
        if not isinstance(self.router, SphericalRouterConfig):
            raise ValueError("router must be a SphericalRouterConfig instance.")
        if self.out_classes is not None:
            RangeValidator.require_positive_int(self.out_classes, "out_classes", minimum=1)
        if self.mlp_hidden is not None:
            RangeValidator.require_positive_int(self.mlp_hidden, "mlp_hidden", minimum=1)

    def is_higher_order_layer(self, layer_index: int) -> bool:
        """Determine whether a given transformer block uses higher-order routing.

        Args:
            layer_index: Zero-based layer index in ``[0, n_layers - 1]``.

        Returns:
            True when the layer uses spherical or simplicial higher-order routing.

        Raises:
            ValueError: If ``layer_index`` is outside ``[0, n_layers - 1]``.
        """
        if layer_index < 0 or layer_index >= self.n_layers:
            raise ValueError(
                f"layer_index ({layer_index}) must lie in [0, {self.n_layers - 1}]."
            )
        if self.architecture.is_pure_higher_order():
            return True
        if self.architecture.is_hybrid_higher_order():
            return (layer_index + 1) % 4 == 0 or (
                self.n_layers < 4 and layer_index == self.n_layers - 1
            )
        return False


@dataclass(frozen=True, slots=True)
class WireTelemetry:
    """Measured spherical convex-hull width and pairwise wire-length telemetry."""

    hull_cost: float
    pairwise_cost: float
    wire_ratio: float
    physical_hull_cost: float | None = None

    def __post_init__(self) -> None:
        """Validate non-negativity and finiteness of recorded wire telemetry.

        Raises:
            ValueError: If any metric is negative or non-finite.
        """
        RangeValidator.require_finite_float(self.hull_cost, "hull_cost", minimum=0.0)
        RangeValidator.require_finite_float(self.pairwise_cost, "pairwise_cost", minimum=0.0)
        RangeValidator.require_finite_float(self.wire_ratio, "wire_ratio", minimum=0.0)
        if self.physical_hull_cost is not None:
            RangeValidator.require_finite_float(
                self.physical_hull_cost, "physical_hull_cost", minimum=0.0
            )


@dataclass(frozen=True, slots=True)
class PairedComparisonStats:
    """Paired per-seed difference and exact Student-t hypothesis test summary."""

    mean_delta: float
    sd_delta: float
    t_statistic: float
    p_value: float
    degrees_of_freedom: int

    def __post_init__(self) -> None:
        """Validate numerical invariants of paired Student-t test outputs.

        Raises:
            ValueError: If statistics are non-finite or degrees of freedom are invalid.
        """
        RangeValidator.require_finite_float(self.mean_delta, "mean_delta")
        RangeValidator.require_finite_float(self.sd_delta, "sd_delta", minimum=0.0)
        RangeValidator.require_finite_float(self.t_statistic, "t_statistic")
        RangeValidator.require_finite_float(
            self.p_value, "p_value", minimum=0.0, maximum=1.0
        )
        RangeValidator.require_positive_int(
            self.degrees_of_freedom, "degrees_of_freedom", minimum=1
        )


@dataclass(frozen=True, slots=True)
class TwoProportionZTestResult:
    """Two-sided two-proportion z-test result for binary evaluation benchmarks."""

    rate_a: float
    rate_b: float
    sample_size: int
    z_statistic: float
    p_value: float

    def __post_init__(self) -> None:
        """Validate proportions, sample count, z-statistic, and p-value bounds.

        Raises:
            ValueError: If probabilities fall outside [0, 1] or statistics are non-finite.
        """
        RangeValidator.require_finite_float(self.rate_a, "rate_a", minimum=0.0, maximum=1.0)
        RangeValidator.require_finite_float(self.rate_b, "rate_b", minimum=0.0, maximum=1.0)
        RangeValidator.require_positive_int(self.sample_size, "sample_size", minimum=1)
        RangeValidator.require_finite_float(self.z_statistic, "z_statistic")
        RangeValidator.require_finite_float(
            self.p_value, "p_value", minimum=0.0, maximum=1.0
        )


@dataclass(frozen=True, slots=True)
class SimplicialContractionResult:
    """Output vectors from pure-Python relative-lag simplicial complex contraction."""

    routed_message: tuple[float, ...]
    anchored_summary: tuple[float, ...]

    def __post_init__(self) -> None:
        """Validate vector dimensions and finiteness of simplicial contraction outputs.

        Raises:
            ValueError: If vectors are empty, mismatched in length, or contain non-finite floats.
        """
        if not self.routed_message:
            raise ValueError("routed_message must not be empty.")
        if len(self.routed_message) != len(self.anchored_summary):
            raise ValueError("routed_message and anchored_summary must share dimension.")
        for idx, value in enumerate(self.routed_message):
            RangeValidator.require_finite_float(value, f"routed_message[{idx}]")
        for idx, value in enumerate(self.anchored_summary):
            RangeValidator.require_finite_float(value, f"anchored_summary[{idx}]")


@dataclass(frozen=True, slots=True)
class ArchitectureSummaryRecord:
    """Multi-seed aggregated benchmark summary for one of the eight routing architectures."""

    architecture: RoutingArchitecture
    non_emb_params: int
    seed_count: int
    xor_acc_mean: float
    xor_acc_sd: float
    val_nll_mean: float
    val_nll_sd: float
    val_ppl_mean: float
    val_ppl_sd: float
    hull_cost_mean: float
    wire_ratio_mean: float
    total_params: int | None = None
    paired_delta_nll: float | None = None
    paired_t_stat: float | None = None
    paired_p_value: float | None = None
    tok_per_sec_mean: float | None = None

    def __post_init__(self) -> None:
        """Validate parameter counts, aggregated metrics, and optional paired statistics.

        Raises:
            ValueError: If counts, accuracies, losses, or paired statistics are invalid.
        """
        if not isinstance(self.architecture, RoutingArchitecture):
            raise ValueError("architecture must be a RoutingArchitecture.")
        RangeValidator.require_positive_int(self.non_emb_params, "non_emb_params", minimum=1)
        RangeValidator.require_positive_int(self.seed_count, "seed_count", minimum=1)
        RangeValidator.require_finite_float(
            self.xor_acc_mean, "xor_acc_mean", minimum=0.0, maximum=100.0
        )
        RangeValidator.require_finite_float(self.xor_acc_sd, "xor_acc_sd", minimum=0.0)
        RangeValidator.require_finite_float(
            self.val_nll_mean, "val_nll_mean", minimum=0.0, is_strict_min=True
        )
        RangeValidator.require_finite_float(self.val_nll_sd, "val_nll_sd", minimum=0.0)
        RangeValidator.require_finite_float(self.val_ppl_mean, "val_ppl_mean", minimum=1.0)
        RangeValidator.require_finite_float(self.val_ppl_sd, "val_ppl_sd", minimum=0.0)
        RangeValidator.require_finite_float(self.hull_cost_mean, "hull_cost_mean", minimum=0.0)
        RangeValidator.require_finite_float(self.wire_ratio_mean, "wire_ratio_mean", minimum=0.0)
        if self.total_params is not None:
            RangeValidator.require_positive_int(
                self.total_params, "total_params", minimum=self.non_emb_params
            )
        if self.paired_delta_nll is not None:
            RangeValidator.require_finite_float(self.paired_delta_nll, "paired_delta_nll")
        if self.paired_t_stat is not None:
            RangeValidator.require_finite_float(self.paired_t_stat, "paired_t_stat")
        if self.paired_p_value is not None:
            RangeValidator.require_finite_float(
                self.paired_p_value, "paired_p_value", minimum=0.0, maximum=1.0
            )
        if self.tok_per_sec_mean is not None:
            RangeValidator.require_finite_float(
                self.tok_per_sec_mean, "tok_per_sec_mean", minimum=0.0, is_strict_min=True
            )


@dataclass(frozen=True, slots=True)
class ScalingEvaluationRecord:
    """Single-tier scaling law and optional zero-shot OOD evaluation record."""

    tier: str
    architecture: RoutingArchitecture
    d_model: int
    n_layers: int
    n_heads: int
    non_emb_params: int
    total_params: int
    final_nll: float
    final_ppl: float
    hull_cost: float
    final_wire_ratio: float
    tok_per_sec: float
    has_ood_eval: bool = False
    wikitext_nll: float | None = None
    wikitext_ppl: float | None = None
    cloze_acc: float | None = None
    cloze_word_ppl: float | None = None
    extrap_first_half_nll: float | None = None
    extrap_second_half_nll: float | None = None

    def __post_init__(self) -> None:
        """Validate tier metadata, parameter counts, and optional OOD metrics.

        Raises:
            ValueError: If metadata, parameter counts, or OOD metrics are invalid.
        """
        RangeValidator.require_non_empty_str(self.tier, "tier")
        if not isinstance(self.architecture, RoutingArchitecture):
            raise ValueError("architecture must be a RoutingArchitecture.")
        RangeValidator.require_positive_int(self.d_model, "d_model", minimum=2)
        RangeValidator.require_positive_int(self.n_layers, "n_layers", minimum=1)
        RangeValidator.require_positive_int(self.n_heads, "n_heads", minimum=1)
        RangeValidator.require_positive_int(self.non_emb_params, "non_emb_params", minimum=1)
        RangeValidator.require_positive_int(
            self.total_params, "total_params", minimum=self.non_emb_params
        )
        RangeValidator.require_finite_float(
            self.final_nll, "final_nll", minimum=0.0, is_strict_min=True
        )
        RangeValidator.require_finite_float(self.final_ppl, "final_ppl", minimum=1.0)
        RangeValidator.require_finite_float(self.hull_cost, "hull_cost", minimum=0.0)
        RangeValidator.require_finite_float(
            self.final_wire_ratio, "final_wire_ratio", minimum=0.0
        )
        RangeValidator.require_finite_float(
            self.tok_per_sec, "tok_per_sec", minimum=0.0, is_strict_min=True
        )
        if not isinstance(self.has_ood_eval, bool):
            raise ValueError("has_ood_eval must be a bool.")

        ood_fields: tuple[tuple[str, float | None, float], ...] = (
            ("wikitext_nll", self.wikitext_nll, 0.0),
            ("wikitext_ppl", self.wikitext_ppl, 1.0),
            ("cloze_acc", self.cloze_acc, 0.0),
            ("cloze_word_ppl", self.cloze_word_ppl, 1.0),
            ("extrap_first_half_nll", self.extrap_first_half_nll, 0.0),
            ("extrap_second_half_nll", self.extrap_second_half_nll, 0.0),
        )
        for name, value, min_bound in ood_fields:
            if self.has_ood_eval and value is None:
                raise ValueError(f"{name} must be present when has_ood_eval is True.")
            if value is not None:
                RangeValidator.require_finite_float(value, name, minimum=min_bound)
        if self.cloze_acc is not None:
            RangeValidator.require_finite_float(
                self.cloze_acc, "cloze_acc", minimum=0.0, maximum=100.0
            )
