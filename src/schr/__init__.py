"""Spherical Convex-Hull Routing (SCHR) for simplicial tensor contractions."""

from __future__ import annotations

# project library imports
from schr.complexity import ArchitectureCostAnalyzer
from schr.config import (
    ArchitectureSummaryRecord,
    CompiledSystemsRecord,
    GeometricPricingMode,
    MissingDependencyError,
    ModelConfig,
    PairedComparisonStats,
    PricingAblationRecord,
    RangeValidator,
    RoutingArchitecture,
    ScalingEvaluationRecord,
    SchemaValidationError,
    SchrError,
    SimplicialContractionResult,
    SphericalRouterConfig,
    TwoProportionZTestResult,
    WireTelemetry,
)
from schr.geometry import CayleyOrthogonalProjector, SudakovFerniqueCalibrator
from schr.neural import (
    IsoParameterModelFactory,
    NeuralDependencyGuard,
    RMSNorm,
    RoleRotatedSimplicialRouter,
    RoPECausalAttention,
    SimplicialLanguageModel,
    SimplicialTransformerBlock,
    SlidingWindowRoPECausalAttention,
    SphericalHullRouter,
    SwiGLUFeedForward,
)
from schr.statistics import BenchmarkArchiveReader, PairedExperimentEvaluator

__version__: str = "1.0.0"

__all__: tuple[str, ...] = (
    "ArchitectureCostAnalyzer",
    "ArchitectureSummaryRecord",
    "BenchmarkArchiveReader",
    "CayleyOrthogonalProjector",
    "CompiledSystemsRecord",
    "GeometricPricingMode",
    "IsoParameterModelFactory",
    "MissingDependencyError",
    "ModelConfig",
    "NeuralDependencyGuard",
    "PairedComparisonStats",
    "PairedExperimentEvaluator",
    "PricingAblationRecord",
    "RMSNorm",
    "RangeValidator",
    "RoleRotatedSimplicialRouter",
    "RoPECausalAttention",
    "RoutingArchitecture",
    "ScalingEvaluationRecord",
    "SchemaValidationError",
    "SchrError",
    "SimplicialContractionResult",
    "SimplicialLanguageModel",
    "SimplicialTransformerBlock",
    "SlidingWindowRoPECausalAttention",
    "SphericalHullRouter",
    "SphericalRouterConfig",
    "SudakovFerniqueCalibrator",
    "SwiGLUFeedForward",
    "TwoProportionZTestResult",
    "WireTelemetry",
    "__version__",
)
