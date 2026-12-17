"""Unit tests for iso-parameter counting, FLOPs scaling, HBM traffic, and neural guards."""

from __future__ import annotations

# standard library imports
import unittest

# project library imports
from schr import (
    ArchitectureCostAnalyzer,
    IsoParameterModelFactory,
    MissingDependencyError,
    ModelConfig,
    NeuralDependencyGuard,
    RMSNorm,
    RoleRotatedSimplicialRouter,
    RoPECausalAttention,
    RoutingArchitecture,
    SimplicialLanguageModel,
    SphericalHullRouter,
    SphericalRouterConfig,
    SwiGLUFeedForward,
)


class TestArchitectureCostAnalyzer(unittest.TestCase):
    """Tests for exact iso-parameter accounting, FLOPs/token scaling, and memory traffic."""

    def test_medium_38m_exact_parameter_counts(self) -> None:
        """Verify all eight 38M-tier non-embedding parameter counts match A100 checkpoints."""
        expected_non_emb: dict[RoutingArchitecture, int] = {
            RoutingArchitecture.PAIRWISE_ROPE: 37_958_144,
            RoutingArchitecture.DILATED_WINDOW: 38_099_672,
            RoutingArchitecture.HYBRID_DILATED: 38_067_254,
            RoutingArchitecture.HYBRID_UNPRICED_SPHERICAL: 38_067_254,
            RoutingArchitecture.HYBRID_SCHR_CP: 38_067_254,
            RoutingArchitecture.PURE_SCHR_CP: 38_099_672,
            RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL: 38_073_551,
            RoutingArchitecture.PURE_SCHR_SIMPLICIAL: 37_829_948,
        }
        router_cfg = SphericalRouterConfig(arity=4, place_dim=4, num_sweeps=4, causal_window=128)
        for architecture, expected_count in expected_non_emb.items():
            cfg = ModelConfig(
                architecture=architecture,
                vocab_size=50304,
                d_model=512,
                n_layers=12,
                n_heads=8,
                router=router_cfg,
            )
            self.assertEqual(
                ArchitectureCostAnalyzer.non_embedding_params(cfg),
                expected_count,
            )

    def test_small_and_large_scaling_parameter_counts(self) -> None:
        """Verify 14M and 85M/124M scaling-law non-embedding and total parameter counts."""
        router_cfg = SphericalRouterConfig(arity=4, place_dim=4, num_sweeps=4, causal_window=128)
        cases: tuple[tuple[int, int, int, RoutingArchitecture, int, int], ...] = (
            (384, 8, 6, RoutingArchitecture.PAIRWISE_ROPE, 14_162_304, 33_479_040),
            (384, 8, 6, RoutingArchitecture.HYBRID_SCHR_CP, 14_167_716, 33_484_452),
            (384, 8, 6, RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL, 14_170_890, 33_487_626),
            (768, 12, 12, RoutingArchitecture.PAIRWISE_ROPE, 84_953_856, 123_587_328),
            (768, 12, 12, RoutingArchitecture.HYBRID_SCHR_CP, 84_970_038, 123_603_510),
            (768, 12, 12, RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL, 84_979_407, 123_612_879),
        )
        for d_model, n_layers, n_heads, arch, exp_non_emb, exp_total in cases:
            cfg = ModelConfig(
                architecture=arch,
                vocab_size=50304,
                d_model=d_model,
                n_layers=n_layers,
                n_heads=n_heads,
                router=router_cfg,
            )
            self.assertEqual(ArchitectureCostAnalyzer.non_embedding_params(cfg), exp_non_emb)
            self.assertEqual(ArchitectureCostAnalyzer.total_params(cfg), exp_total)

    def test_matched_mlp_hidden_alignment(self) -> None:
        """Verify matched SwiGLU widths align to multiples of 16 across architectures."""
        router_cfg = SphericalRouterConfig(arity=4, place_dim=4, num_sweeps=4, causal_window=128)
        expected_widths: dict[RoutingArchitecture, int] = {
            RoutingArchitecture.PAIRWISE_ROPE: 1376,
            RoutingArchitecture.HYBRID_SCHR_CP: 1424,
            RoutingArchitecture.PURE_SCHR_CP: 1552,
            RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL: 1424,
            RoutingArchitecture.PURE_SCHR_SIMPLICIAL: 1536,
        }
        for arch, expected_width in expected_widths.items():
            cfg = ModelConfig(
                architecture=arch,
                d_model=512,
                n_layers=12,
                n_heads=8,
                router=router_cfg,
            )
            matched = ArchitectureCostAnalyzer.matched_mlp_hidden(cfg)
            self.assertEqual(matched, expected_width)
            self.assertEqual(matched % 16, 0)

    def test_forward_flops_per_token_scaling(self) -> None:
        """Verify forward MFLOPs/token scaling matches analytical context curves."""
        router_cfg = SphericalRouterConfig(
            arity=4,
            place_dim=4,
            num_sweeps=4,
            causal_window=128,
            num_width_dirs=64,
        )
        expected_at_512_and_8192: dict[RoutingArchitecture, tuple[float, float]] = {
            RoutingArchitecture.PAIRWISE_ROPE: (81.59232, 175.96416),
            RoutingArchitecture.HYBRID_SCHR_CP: (78.569472, 149.348352),
            RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL: (78.753792, 149.532672),
            RoutingArchitecture.PURE_SCHR_SIMPLICIAL: (70.238208, 70.238208),
        }
        for arch, (mflops_512, mflops_8192) in expected_at_512_and_8192.items():
            cfg = ModelConfig(
                architecture=arch,
                d_model=512,
                n_layers=12,
                n_heads=8,
                router=router_cfg,
                mlp_hidden=1360,
            )
            self.assertAlmostEqual(
                ArchitectureCostAnalyzer.forward_flops_per_token(cfg, 512) / 1.0e6,
                mflops_512,
                places=6,
            )
            self.assertAlmostEqual(
                ArchitectureCostAnalyzer.forward_flops_per_token(cfg, 8192) / 1.0e6,
                mflops_8192,
                places=6,
            )

    def test_unfold_gather_element_ratio_exceeds_ten_x(self) -> None:
        """Verify zero-unfold direct gather reduces HBM gather traffic by >10x at W=128."""
        ratio = ArchitectureCostAnalyzer.unfold_gather_element_ratio(
            sequence_length=512,
            causal_window=128,
            num_sweeps=4,
            arity=4,
        )
        self.assertAlmostEqual(ratio, 127.0 / 12.0, places=9)
        self.assertGreater(ratio, 10.0)

    def test_neural_dependency_guard_behavior(self) -> None:
        """Verify neural layer instantiation fails cleanly when PyTorch is absent."""
        if not NeuralDependencyGuard.is_torch_available():
            cfg = ModelConfig(d_model=64, n_layers=4, n_heads=4)
            with self.assertRaises(MissingDependencyError):
                RMSNorm(64)
            with self.assertRaises(MissingDependencyError):
                SwiGLUFeedForward(64, 128)
            with self.assertRaises(MissingDependencyError):
                RoPECausalAttention(64, 4)
            with self.assertRaises(MissingDependencyError):
                SphericalHullRouter(64)
            with self.assertRaises(MissingDependencyError):
                RoleRotatedSimplicialRouter(64)
            with self.assertRaises(MissingDependencyError):
                SimplicialLanguageModel(cfg)
            with self.assertRaises(MissingDependencyError):
                IsoParameterModelFactory.build(
                    architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
                    d_model=64,
                    n_layers=4,
                    n_heads=4,
                )


if __name__ == "__main__":
    unittest.main()
