"""Unit tests for iso-parameter counting, FLOPs scaling, HBM traffic, and neural guards."""

from __future__ import annotations

# standard library imports
import unittest

# project library imports
from schr import (
    ArchitectureCostAnalyzer,
    AutoregressiveDecodeCache,
    GeometricPricingMode,
    IntraLayerHeadSplitAttention,
    IsoParameterModelFactory,
    MissingDependencyError,
    ModelConfig,
    NeuralDependencyGuard,
    PerHeadRMSNorm,
    ProductSphereSimplicialRouter,
    RMSNorm,
    RoleRotatedSimplicialRouter,
    RoPECausalAttention,
    RoutingArchitecture,
    SchemaValidationError,
    SimplicialLanguageModel,
    SlidingWindowRoPECausalAttention,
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
            (384, 8, 6, RoutingArchitecture.HYBRID_DILATED, 14_167_716, 33_484_452),
            (384, 8, 6, RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE, 14_162_304, 33_479_040),
            (384, 8, 6, RoutingArchitecture.HYBRID_SCHR_CP, 14_167_716, 33_484_452),
            (384, 8, 6, RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL, 14_170_890, 33_487_626),
            (768, 12, 12, RoutingArchitecture.PAIRWISE_ROPE, 84_953_856, 123_587_328),
            (768, 12, 12, RoutingArchitecture.HYBRID_DILATED, 84_970_038, 123_603_510),
            (768, 12, 12, RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE, 84_953_856, 123_587_328),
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

    def test_sliding_window_and_pricing_mode_config_invariants(self) -> None:
        """Verify sliding-window 1:3 layer predicates, main-track list, and pricing coercion."""
        self.assertEqual(len(RoutingArchitecture.main_track_architectures()), 8)
        self.assertNotIn(
            RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE,
            RoutingArchitecture.main_track_architectures(),
        )
        self.assertTrue(RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE.uses_sliding_window_rope())
        self.assertFalse(RoutingArchitecture.PAIRWISE_ROPE.uses_sliding_window_rope())

        sw_cfg = ModelConfig(
            architecture=RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE,
            d_model=512,
            n_layers=12,
            n_heads=8,
        )
        self.assertEqual(ArchitectureCostAnalyzer.non_embedding_params(sw_cfg), 37_958_144)
        for layer_idx in range(12):
            self.assertFalse(sw_cfg.is_higher_order_layer(layer_idx))
            is_slot = (layer_idx + 1) % 4 == 0
            self.assertEqual(sw_cfg.is_sliding_window_layer(layer_idx), is_slot)
            self.assertEqual(sw_cfg.is_specialized_layer(layer_idx), is_slot)

        router_pw = SphericalRouterConfig(pricing_mode="pairwise")  # type: ignore[arg-type]
        self.assertEqual(router_pw.pricing_mode, GeometricPricingMode.EXACT_MEAN_PAIRWISE)
        with self.assertRaises(SchemaValidationError):
            GeometricPricingMode.from_name("invalid_pricing")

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
            RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL: (78.729216, 149.508096),
            RoutingArchitecture.PURE_SCHR_SIMPLICIAL: (70.139904, 70.139904),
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

    def test_sliding_window_and_pairwise_pricing_flops(self) -> None:
        """Verify sliding-window and exact pairwise pricing FLOPs formulas."""
        hull_router = SphericalRouterConfig(
            arity=4,
            place_dim=4,
            num_sweeps=4,
            causal_window=128,
            num_width_dirs=64,
            pricing_mode=GeometricPricingMode.CONVEX_HULL_WIDTH,
        )
        pw_router = SphericalRouterConfig(
            arity=4,
            place_dim=4,
            num_sweeps=4,
            causal_window=128,
            num_width_dirs=64,
            pricing_mode=GeometricPricingMode.EXACT_MEAN_PAIRWISE,
        )
        rope_cfg = ModelConfig(
            architecture=RoutingArchitecture.PAIRWISE_ROPE,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=hull_router,
            mlp_hidden=1360,
        )
        sw_cfg = ModelConfig(
            architecture=RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=hull_router,
            mlp_hidden=1360,
        )
        self.assertAlmostEqual(
            ArchitectureCostAnalyzer.forward_flops_per_token(sw_cfg, 64),
            ArchitectureCostAnalyzer.forward_flops_per_token(rope_cfg, 64),
            places=6,
        )
        self.assertLess(
            ArchitectureCostAnalyzer.forward_flops_per_token(sw_cfg, 512),
            ArchitectureCostAnalyzer.forward_flops_per_token(rope_cfg, 512),
        )
        self.assertLess(
            ArchitectureCostAnalyzer.forward_flops_per_token(sw_cfg, 8192),
            ArchitectureCostAnalyzer.forward_flops_per_token(rope_cfg, 8192),
        )

        hyb_hull = ModelConfig(
            architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=hull_router,
            mlp_hidden=1360,
        )
        hyb_pw = ModelConfig(
            architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=pw_router,
            mlp_hidden=1360,
        )
        self.assertEqual(
            ArchitectureCostAnalyzer.non_embedding_params(hyb_hull),
            ArchitectureCostAnalyzer.non_embedding_params(hyb_pw),
        )
        per_layer_diff = (2 * 4 * 4 * 4 * 64) - (4 * 6 * 12)
        self.assertAlmostEqual(
            ArchitectureCostAnalyzer.forward_flops_per_token(hyb_hull, 512)
            - ArchitectureCostAnalyzer.forward_flops_per_token(hyb_pw, 512),
            float(3 * per_layer_diff),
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

    def test_routing_workspace_and_value_window_bytes(self) -> None:
        """Verify 4D unfold workspace, 128x feature reduction, and zero-unfold savings."""
        value_bytes = ArchitectureCostAnalyzer.value_window_unfold_bytes(
            batch_size=16,
            sequence_length=512,
            feature_dim=512,
            causal_window=128,
            bytes_per_element=2,
        )
        coord_bytes = ArchitectureCostAnalyzer.value_window_unfold_bytes(
            batch_size=16,
            sequence_length=512,
            feature_dim=4,
            causal_window=128,
            bytes_per_element=2,
        )
        self.assertEqual(value_bytes, 1_073_741_824)
        self.assertEqual(coord_bytes, 8_388_608)
        self.assertEqual(value_bytes // coord_bytes, 128)

        zero_ws = ArchitectureCostAnalyzer.routing_workspace_bytes(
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
        naive_ws = ArchitectureCostAnalyzer.routing_workspace_bytes(
            batch_size=16,
            sequence_length=512,
            d_model=512,
            place_dim=4,
            causal_window=128,
            num_sweeps=4,
            arity=4,
            is_zero_unfold=False,
            bytes_per_element=2,
        )
        self.assertEqual(zero_ws, 109_838_336)
        self.assertEqual(naive_ws, 1_183_580_160)
        self.assertEqual(naive_ws - zero_ws, value_bytes)

        self.assertEqual(
            ArchitectureCostAnalyzer.effective_causal_window(
                causal_window=16,
                num_sweeps=4,
                arity=4,
            ),
            25,
        )

        with self.assertRaises(ValueError):
            ArchitectureCostAnalyzer.value_window_unfold_bytes(0, 512, 512, 128, 2)
        with self.assertRaises(ValueError):
            ArchitectureCostAnalyzer.routing_workspace_bytes(
                16, 512, 512, 4, 128, 4, 4, is_zero_unfold=True, bytes_per_element=0
            )
        with self.assertRaises(ValueError):
            ArchitectureCostAnalyzer.routing_workspace_bytes(
                16,
                512,
                512,
                4,
                128,
                4,
                4,
                is_zero_unfold="yes",  # type: ignore[arg-type]
            )

    def test_kv_cache_bytes_per_sequence_scaling_and_boundaries(self) -> None:
        """Verify N=8192 autoregressive KV-cache footprints and O(1) pure SCHR scaling."""
        router_cfg = SphericalRouterConfig(arity=4, place_dim=4, num_sweeps=4, causal_window=128)
        expected_at_8192: dict[RoutingArchitecture, int] = {
            RoutingArchitecture.PAIRWISE_ROPE: 201_326_592,
            RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE: 151_781_376,
            RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL: 151_388_136,
            RoutingArchitecture.PURE_SCHR_SIMPLICIAL: 1_572_768,
        }
        for arch, expected_bytes in expected_at_8192.items():
            cfg = ModelConfig(
                architecture=arch,
                d_model=512,
                n_layers=12,
                n_heads=8,
                router=router_cfg,
            )
            self.assertEqual(
                ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
                    cfg, sequence_length=8192, bytes_per_element=2
                ),
                expected_bytes,
            )

        pure_cfg = ModelConfig(
            architecture=RoutingArchitecture.PURE_SCHR_SIMPLICIAL,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=router_cfg,
        )
        for long_seq in (127, 512, 8192, 65536):
            self.assertEqual(
                ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
                    pure_cfg, sequence_length=long_seq, bytes_per_element=2
                ),
                1_572_768,
            )
        self.assertEqual(
            ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
                pure_cfg, sequence_length=32, bytes_per_element=2
            ),
            12 * 32 * (512 + 4) * 2,
        )
        with self.assertRaises(ValueError):
            ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
                pure_cfg, sequence_length=0, bytes_per_element=2
            )
        with self.assertRaises(ValueError):
            ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
                pure_cfg, sequence_length=128, bytes_per_element=0
            )

    def test_path_b_architectures_params_flops_and_kv_cache(self) -> None:
        """Verify Path B product-sphere, unpriced simplicial, and headsplit accounting."""
        router_cfg = SphericalRouterConfig(arity=4, place_dim=4, num_sweeps=4, causal_window=128)
        unpriced_cfg = ModelConfig(
            architecture=RoutingArchitecture.HYBRID_UNPRICED_SIMPLICIAL,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=router_cfg,
        )
        self.assertTrue(RoutingArchitecture.HYBRID_UNPRICED_SIMPLICIAL.is_hybrid_higher_order())
        self.assertTrue(RoutingArchitecture.HYBRID_UNPRICED_SIMPLICIAL.uses_simplicial_spacetime())
        self.assertTrue(RoutingArchitecture.HYBRID_UNPRICED_SIMPLICIAL.uses_zero_tau_control())
        self.assertEqual(ArchitectureCostAnalyzer.non_embedding_params(unpriced_cfg), 38_073_551)
        self.assertEqual(
            ArchitectureCostAnalyzer.trainable_non_embedding_params(unpriced_cfg),
            38_073_551 - 15,
        )

        hyb_simplicial_cfg = ModelConfig(
            architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=router_cfg,
        )
        self.assertEqual(
            ArchitectureCostAnalyzer.trainable_non_embedding_params(hyb_simplicial_cfg),
            38_073_551 - 12,
        )

        pure_prod_cfg = ModelConfig(
            architecture=RoutingArchitecture.PURE_PRODUCT_SIMPLICIAL,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=router_cfg,
        )
        hyb_prod_cfg = ModelConfig(
            architecture=RoutingArchitecture.HYBRID_PRODUCT_SIMPLICIAL,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=router_cfg,
        )
        split_cfg = ModelConfig(
            architecture=RoutingArchitecture.INTRALAYER_HEADSPLIT_SIMPLICIAL,
            d_model=512,
            n_layers=12,
            n_heads=8,
            router=router_cfg,
        )
        self.assertEqual(pure_prod_cfg.effective_router_heads(), 8)
        self.assertEqual(hyb_prod_cfg.effective_router_heads(), 8)
        self.assertEqual(split_cfg.effective_router_heads(), 4)
        self.assertTrue(split_cfg.is_headsplit_layer(0))
        self.assertTrue(split_cfg.is_specialized_layer(0))
        self.assertEqual(len(RoutingArchitecture.main_track_architectures()), 8)

        for path_b_cfg in (pure_prod_cfg, hyb_prod_cfg, split_cfg):
            matched_mlp = ArchitectureCostAnalyzer.matched_mlp_hidden(path_b_cfg)
            self.assertEqual(matched_mlp % 16, 0)
            total_non_emb = ArchitectureCostAnalyzer.non_embedding_params(path_b_cfg)
            train_non_emb = ArchitectureCostAnalyzer.trainable_non_embedding_params(path_b_cfg)
            self.assertLess(train_non_emb, total_non_emb)

        self.assertAlmostEqual(
            ArchitectureCostAnalyzer.forward_flops_per_token(pure_prod_cfg, 512),
            ArchitectureCostAnalyzer.forward_flops_per_token(pure_prod_cfg, 8192),
            places=6,
        )
        self.assertEqual(
            ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
                pure_prod_cfg, sequence_length=8192, bytes_per_element=2
            ),
            12 * 127 * (512 + 8 * 4) * 2,
        )
        self.assertEqual(
            ArchitectureCostAnalyzer.kv_cache_bytes_per_sequence(
                split_cfg, sequence_length=8192, bytes_per_element=2
            ),
            12 * (2 * 8192 * 256 + 127 * (256 + 4 * 4)) * 2,
        )

        cal_router = SphericalRouterConfig(
            pricing_mode=GeometricPricingMode.EXACT_MEAN_PAIRWISE,
            is_calibrated_pricing=True,
            num_router_heads=4,
            is_differentiable_routing=True,
            can_use_triton_kernel=False,
        )
        self.assertTrue(cal_router.is_calibrated_pricing)
        self.assertEqual(cal_router.num_router_heads, 4)
        self.assertTrue(cal_router.is_differentiable_routing)
        self.assertFalse(cal_router.can_use_triton_kernel)

        with self.assertRaises(ValueError):
            SphericalRouterConfig(num_router_heads=0)
        with self.assertRaises(ValueError):
            SphericalRouterConfig(is_calibrated_pricing="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ModelConfig(
                architecture=RoutingArchitecture.INTRALAYER_HEADSPLIT_SIMPLICIAL,
                d_model=64,
                n_layers=2,
                n_heads=1,
            )
        with self.assertRaises(ValueError):
            ModelConfig(
                architecture=RoutingArchitecture.HYBRID_PRODUCT_SIMPLICIAL,
                d_model=64,
                n_layers=4,
                n_heads=4,
                router=SphericalRouterConfig(num_router_heads=3),
            )

    def test_neural_dependency_guard_behavior(self) -> None:
        """Verify neural layer instantiation fails cleanly when PyTorch is absent."""
        self.assertIsInstance(NeuralDependencyGuard.is_triton_available(), bool)
        if not NeuralDependencyGuard.is_torch_available():
            cfg = ModelConfig(d_model=64, n_layers=4, n_heads=4)
            with self.assertRaises(MissingDependencyError):
                RMSNorm(64)
            with self.assertRaises(MissingDependencyError):
                PerHeadRMSNorm(4, 16)
            with self.assertRaises(MissingDependencyError):
                SwiGLUFeedForward(64, 128)
            with self.assertRaises(MissingDependencyError):
                RoPECausalAttention(64, 4)
            with self.assertRaises(MissingDependencyError):
                SlidingWindowRoPECausalAttention(64, 4, window_size=8)
            with self.assertRaises(MissingDependencyError):
                SphericalHullRouter(64)
            with self.assertRaises(MissingDependencyError):
                RoleRotatedSimplicialRouter(64)
            with self.assertRaises(MissingDependencyError):
                ProductSphereSimplicialRouter(64)
            with self.assertRaises(MissingDependencyError):
                IntraLayerHeadSplitAttention(64, 4)
            with self.assertRaises(MissingDependencyError):
                AutoregressiveDecodeCache(1, 64, [])
            with self.assertRaises(MissingDependencyError):
                SimplicialLanguageModel(cfg)
            with self.assertRaises(MissingDependencyError):
                IsoParameterModelFactory.build(
                    architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
                    d_model=64,
                    n_layers=4,
                    n_heads=4,
                    pricing_mode=GeometricPricingMode.EXACT_MEAN_PAIRWISE,
                )
            with self.assertRaises(MissingDependencyError):
                IsoParameterModelFactory.build(
                    architecture=RoutingArchitecture.HYBRID_SLIDING_WINDOW_ROPE,
                    d_model=64,
                    n_layers=4,
                    n_heads=4,
                )


if __name__ == "__main__":
    unittest.main()
