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
    AutoregressiveDecodeCache,
    IntraLayerHeadSplitAttention,
    IsoParameterModelFactory,
    NeuralDependencyGuard,
    PerHeadRMSNorm,
    ProductSphereSimplicialRouter,
    RMSNorm,
    RoleRotatedSimplicialRouter,
    RoPECausalAttention,
    SimplicialContractionDispatcher,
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
    "AutoregressiveDecodeCache",
    "BenchmarkArchiveReader",
    "CayleyOrthogonalProjector",
    "CompiledSystemsRecord",
    "GeometricPricingMode",
    "IntraLayerHeadSplitAttention",
    "IsoParameterModelFactory",
    "MissingDependencyError",
    "ModelConfig",
    "NeuralDependencyGuard",
    "PairedComparisonStats",
    "PairedExperimentEvaluator",
    "PerHeadRMSNorm",
    "PricingAblationRecord",
    "ProductSphereSimplicialRouter",
    "RMSNorm",
    "RangeValidator",
    "RoleRotatedSimplicialRouter",
    "RoPECausalAttention",
    "RoutingArchitecture",
    "ScalingEvaluationRecord",
    "SchemaValidationError",
    "SchrError",
    "SimplicialContractionDispatcher",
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
