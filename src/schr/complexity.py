"""Analytical parameter matching, FLOPs/token scaling, and HBM gather traffic."""

from __future__ import annotations

# standard library imports
from dataclasses import replace

# project library imports
from schr.config import (
    GeometricPricingMode,
    ModelConfig,
    RangeValidator,
    RoutingArchitecture,
)


class ArchitectureCostAnalyzer:
    """Analytical parameter counts, FLOPs/token, and memory-traffic formulas."""

    @staticmethod
    def base_mlp_hidden(d_model: int) -> int:
        """Compute the 16-aligned SwiGLU base hidden width ceil_16(8 * d_model / 3).

        Args:
            d_model: Model hidden dimension.

        Returns:
            Base SwiGLU intermediate dimension aligned to a multiple of 16.

        Raises:
            ValueError: If ``d_model < 2``.
        """
        RangeValidator.require_positive_int(d_model, "d_model", minimum=2)
        return ((int(8 * d_model / 3) + 15) // 16) * 16

    @staticmethod
    def layer_mixer_params(
        config: ModelConfig,
        is_higher_order: bool,
        is_headsplit: bool = False,
    ) -> int:
        """Count learnable parameters in a single attention, headsplit, or router block.

        Args:
            config: Validated model configuration.
            is_higher_order: Whether the block is a higher-order router rather than RoPE-MHSA.
            is_headsplit: Whether the block splits heads between RoPE and product-sphere.

        Returns:
            Exact scalar parameter count of the mixer module.
        """
        d_model = config.d_model
        arity = config.router.arity
        place_dim = config.router.place_dim
        num_sweeps = config.router.num_sweeps

        if is_headsplit:
            head_dim = d_model // config.n_heads
            h_attn = config.n_heads // 2
            h_r = config.n_heads - h_attn
            d_attn = h_attn * head_dim
            d_router = h_r * head_dim
            return (
                3 * d_model * d_attn
                + 2 * d_model * d_router
                + d_model * d_model
                + d_model * h_r * place_dim
                + (arity + 3) * d_router
                + h_r * (num_sweeps * (place_dim + 1) + (arity - 1) * place_dim * place_dim + 1)
            )

        if not is_higher_order:
            return 4 * d_model * d_model

        if config.architecture.uses_product_sphere_routing():
            h_r = config.effective_router_heads()
            return (
                3 * d_model * d_model
                + d_model * h_r * place_dim
                + (arity + 3) * d_model
                + h_r * (num_sweeps * (place_dim + 1) + (arity - 1) * place_dim * place_dim + 1)
            )

        if config.architecture.uses_simplicial_spacetime():
            return (
                3 * d_model * d_model
                + d_model * place_dim
                + (arity + 3) * d_model
                + num_sweeps * (place_dim + 1)
                + (arity - 1) * place_dim * place_dim
                + 1
            )

        return (
            3 * d_model * d_model
            + d_model * place_dim
            + 3 * d_model
            + num_sweeps * place_dim
            + 2
        )

    @staticmethod
    def layer_frozen_mixer_params(
        config: ModelConfig,
        is_higher_order: bool,
        is_headsplit: bool = False,
    ) -> int:
        """Count non-trainable (requires_grad=False) parameters in a single mixer block.

        Args:
            config: Validated model configuration.
            is_higher_order: Whether the block is a higher-order router.
            is_headsplit: Whether the block is an intra-layer headsplit module.

        Returns:
            Exact count of frozen buffer-like parameters in the mixer module.
        """
        if not is_higher_order and not is_headsplit:
            return 0
        is_zero_tau = config.architecture.uses_zero_tau_control() or config.router.is_zero_tau
        is_fixed = (
            config.architecture.uses_fixed_dilated_window() or config.router.is_fixed_dilated
        )
        num_sweeps = config.router.num_sweeps
        place_dim = config.router.place_dim

        if is_headsplit or config.architecture.uses_product_sphere_routing():
            h_r = config.effective_router_heads()
            return h_r * num_sweeps + (h_r if is_zero_tau else 0)

        if config.architecture.uses_simplicial_spacetime():
            return num_sweeps + (1 if is_zero_tau else 0)

        frozen = 1 if (is_zero_tau or is_fixed) else 0
        if is_fixed:
            frozen += num_sweeps * place_dim
        return frozen

    @classmethod
    def non_embedding_params_for_mlp(
        cls,
        config: ModelConfig,
        mlp_hidden: int,
    ) -> int:
        """Compute non-embedding parameters for a specified SwiGLU width.

        Args:
            config: Validated model configuration.
            mlp_hidden: SwiGLU intermediate hidden width per block.

        Returns:
            Exact count of all non-embedding, non-head parameters.
        """
        RangeValidator.require_positive_int(mlp_hidden, "mlp_hidden", minimum=1)
        d_model = config.d_model
        total = d_model  # final RMSNorm
        for layer_idx in range(config.n_layers):
            is_ho = config.is_higher_order_layer(layer_idx)
            is_hs = config.is_headsplit_layer(layer_idx)
            mixer_params = cls.layer_mixer_params(
                config, is_higher_order=is_ho, is_headsplit=is_hs
            )
            block_norms = 2 * d_model
            mlp_params = 3 * d_model * mlp_hidden
            total += block_norms + mixer_params + mlp_params
        return total

    @classmethod
    def matched_mlp_hidden(cls, config: ModelConfig) -> int:
        """Compute the 16-aligned iso-parameter SwiGLU hidden width for ``config``.

        Matches the total non-embedding parameter count to the ``rope_mhsa``
        baseline at identical ``(d_model, n_layers, n_heads)`` unless ``config.mlp_hidden``
        is explicitly specified.

        Args:
            config: Validated model configuration.

        Returns:
            Matched SwiGLU intermediate width (multiple of 16, at least 16).
        """
        if config.mlp_hidden is not None:
            return config.mlp_hidden

        base_mlp = cls.base_mlp_hidden(config.d_model)
        if config.architecture == RoutingArchitecture.PAIRWISE_ROPE:
            return base_mlp

        baseline_cfg = replace(
            config,
            architecture=RoutingArchitecture.PAIRWISE_ROPE,
            mlp_hidden=None,
        )
        target_non_emb = cls.non_embedding_params_for_mlp(baseline_cfg, base_mlp)
        probe_non_emb = cls.non_embedding_params_for_mlp(config, base_mlp)
        deficit = target_non_emb - probe_non_emb
        delta_h = round(deficit / (3 * config.d_model * config.n_layers * 16)) * 16
        return max(16, base_mlp + delta_h)

    @classmethod
    def non_embedding_params(cls, config: ModelConfig) -> int:
        """Compute exact non-embedding parameter count for the iso-parameter model.

        Args:
            config: Validated model configuration.

        Returns:
            Exact non-embedding parameter count matching PyTorch instantiation.
        """
        mlp_h = cls.matched_mlp_hidden(config)
        return cls.non_embedding_params_for_mlp(config, mlp_h)

    @classmethod
    def trainable_non_embedding_params(cls, config: ModelConfig) -> int:
        """Compute exact gradient-receiving non-embedding parameter count.

        Excludes frozen calibration/log-lag parameters (e.g., ``raw_time_lambdas``,
        and ``raw_tau`` when ``is_zero_tau=True``).

        Args:
            config: Validated model configuration.

        Returns:
            Exact count of non-embedding parameters with ``requires_grad=True``.
        """
        total_non_emb = cls.non_embedding_params(config)
        frozen_total = 0
        for layer_idx in range(config.n_layers):
            frozen_total += cls.layer_frozen_mixer_params(
                config,
                is_higher_order=config.is_higher_order_layer(layer_idx),
                is_headsplit=config.is_headsplit_layer(layer_idx),
            )
        return total_non_emb - frozen_total

    @classmethod
    def total_params(cls, config: ModelConfig) -> int:
        """Compute exact total unique parameters including tied or separate head weights.

        Args:
            config: Validated model configuration.

        Returns:
            Total unique parameter count.
        """
        non_emb = cls.non_embedding_params(config)
        emb_params = config.vocab_size * config.d_model
        if config.out_classes is None:
            return non_emb + emb_params
        return non_emb + emb_params + config.out_classes * config.d_model

    @staticmethod
    def _simplicial_router_flops(
        d_in: int,
        rank: int,
        num_router_heads: int,
        place_dim: int,
        arity: int,
        num_sweeps: int,
        num_width_dirs: int,
        eff_window: int,
        pricing_mode: GeometricPricingMode,
        is_differentiable: bool,
        has_output_proj: bool,
    ) -> float:
        """Compute per-token FLOPs for single- or product-sphere simplicial routing."""
        proj_flops = (
            4.0 * d_in * rank
            + (2.0 * rank * d_in if has_output_proj else 0.0)
            + 2.0 * d_in * num_router_heads * place_dim
        )
        distance_scan = 4.0 * num_router_heads * num_sweeps * (arity - 1) * eff_window * place_dim
        if pricing_mode == GeometricPricingMode.EXACT_MEAN_PAIRWISE:
            pricing_flops = float(
                num_router_heads * num_sweeps * (arity * (arity - 1) // 2) * (3 * place_dim)
            )
        else:
            pricing_flops = float(
                2 * num_router_heads * num_sweeps * arity * place_dim * num_width_dirs
            )
        contraction_flops = (
            2.0 * num_sweeps * (arity + 1) * rank
            + 6.0 * num_sweeps * (arity - 1) * rank
        )
        ste_gather_flops = (
            2.0 * num_sweeps * (arity - 1) * eff_window * rank if is_differentiable else 0.0
        )
        return proj_flops + distance_scan + pricing_flops + contraction_flops + ste_gather_flops

    @classmethod
    def forward_flops_per_token(
        cls,
        config: ModelConfig,
        sequence_length: int,
    ) -> float:
        """Compute theoretical forward FLOPs per token (multiply-add = 2 FLOPs).

        Accounts for layer-wise RoPE-MHSA, sliding-window RoPE, SCHR-CP,
        SCHR-Simplicial, product-sphere simplicial, or intra-layer headsplit
        routing plus SwiGLU MLP FLOPs across all layers.

        Args:
            config: Validated model configuration (uses ``config.mlp_hidden`` if set,
                otherwise ``matched_mlp_hidden(config)``).
            sequence_length: Context length N >= 1 in tokens.

        Returns:
            Total forward FLOPs per token across all transformer blocks.

        Raises:
            ValueError: If ``sequence_length < 1``.
        """
        RangeValidator.require_positive_int(sequence_length, "sequence_length", minimum=1)
        mlp_h = cls.matched_mlp_hidden(config)
        d_model = config.d_model
        arity = config.router.arity
        place_dim = config.router.place_dim
        num_sweeps = config.router.num_sweeps
        q_dirs = config.router.num_width_dirs
        eff_window = min(config.router.causal_window, sequence_length)
        is_diff = (
            config.router.is_differentiable_routing
            or config.architecture.uses_differentiable_routing()
        )
        h_r = config.effective_router_heads()

        mlp_flops = 6.0 * d_model * mlp_h
        rope_layer_flops = 8.0 * (d_model * d_model) + 2.0 * sequence_length * d_model
        avg_window_keys = eff_window * (1.0 - (eff_window / (2.0 * sequence_length)))
        sliding_window_layer_flops = (
            8.0 * (d_model * d_model) + 4.0 * avg_window_keys * d_model
        )

        distance_scan_flops = (
            0.0
            if config.architecture.uses_fixed_dilated_window()
            else 4.0 * num_sweeps * eff_window * place_dim
        )
        quadrature_pricing_flops = 2.0 * num_sweeps * arity * place_dim * q_dirs
        simplicial_pricing_flops = (
            float(num_sweeps * (arity * (arity - 1) // 2) * (3 * place_dim))
            if config.router.pricing_mode == GeometricPricingMode.EXACT_MEAN_PAIRWISE
            else quadrature_pricing_flops
        )
        spherical_hull_layer_flops = (
            6.0 * (d_model * d_model)
            + 2.0 * d_model * place_dim
            + distance_scan_flops
            + quadrature_pricing_flops
            + 2.0 * num_sweeps * (arity + 1) * d_model
        )
        simplicial_layer_flops = (
            spherical_hull_layer_flops
            - distance_scan_flops
            - quadrature_pricing_flops
            + simplicial_pricing_flops
            + 6.0 * num_sweeps * (arity - 1) * d_model
            + 4.0 * num_sweeps * (arity - 1) * eff_window * place_dim
        )
        product_simplicial_layer_flops = cls._simplicial_router_flops(
            d_in=d_model,
            rank=d_model,
            num_router_heads=h_r,
            place_dim=place_dim,
            arity=arity,
            num_sweeps=num_sweeps,
            num_width_dirs=q_dirs,
            eff_window=eff_window,
            pricing_mode=config.router.pricing_mode,
            is_differentiable=is_diff,
            has_output_proj=True,
        )
        head_dim = d_model // config.n_heads
        h_attn = config.n_heads // 2
        d_attn = h_attn * head_dim
        d_router = h_r * head_dim
        headsplit_layer_flops = (
            6.0 * d_model * d_attn
            + 2.0 * sequence_length * d_attn
            + 2.0 * d_model * d_model
            + cls._simplicial_router_flops(
                d_in=d_model,
                rank=d_router,
                num_router_heads=h_r,
                place_dim=place_dim,
                arity=arity,
                num_sweeps=num_sweeps,
                num_width_dirs=q_dirs,
                eff_window=eff_window,
                pricing_mode=config.router.pricing_mode,
                is_differentiable=is_diff,
                has_output_proj=False,
            )
        )

        total_flops = 0.0
        for layer_idx in range(config.n_layers):
            if config.is_headsplit_layer(layer_idx):
                mixer_flops = headsplit_layer_flops
            elif config.is_sliding_window_layer(layer_idx):
                mixer_flops = sliding_window_layer_flops
            elif not config.is_higher_order_layer(layer_idx):
                mixer_flops = rope_layer_flops
            elif config.architecture.uses_product_sphere_routing():
                mixer_flops = product_simplicial_layer_flops
            elif config.architecture.uses_simplicial_spacetime():
                mixer_flops = simplicial_layer_flops
            else:
                mixer_flops = spherical_hull_layer_flops
            total_flops += mixer_flops + mlp_flops
        return total_flops

    @staticmethod
    def effective_causal_window(
        causal_window: int,
        num_sweeps: int,
        arity: int,
    ) -> int:
        """Compute effective causal lookback span covering all dilated offsets.

        Args:
            causal_window: Nominal causal lookback window ``W >= 2`` in tokens.
            num_sweeps: Number of causal routing sweeps ``A >= 1``.
            arity: Contraction arity ``k >= 2``.

        Returns:
            Effective causal window length in tokens ``>= causal_window``.

        Raises:
            ValueError: If any argument is outside its valid domain.
        """
        RangeValidator.require_positive_int(causal_window, "causal_window", minimum=2)
        RangeValidator.require_positive_int(num_sweeps, "num_sweeps", minimum=1)
        RangeValidator.require_positive_int(arity, "arity", minimum=2)
        return max(
            causal_window,
            (arity - 1) * (2 ** max(num_sweeps - 1, 0)) + 1,
        )

    @classmethod
    def unfold_gather_element_ratio(
        cls,
        sequence_length: int,
        causal_window: int,
        num_sweeps: int,
        arity: int,
    ) -> float:
        """Compute the HBM gather element ratio of naive 4D unfold vs zero-unfold gather.

        Naive 4D unfold materializes ``u_past`` of shape ``(B, N, w_past, r)`` before
        gathering, whereas zero-unfold direct sequence gather indexes directly into ``u``
        to materialize only ``(B, N, A * (k - 1), r)`` elements.

        Args:
            sequence_length: Sequence length ``N >= 1`` in tokens.
            causal_window: Nominal causal window ``W >= 2`` in tokens.
            num_sweeps: Number of causal sweeps ``A >= 1``.
            arity: Contraction arity ``k >= 2``.

        Returns:
            Dimensionless element ratio ``(N * w_past) / (N * A * (k - 1))``.

        Raises:
            ValueError: If any argument is outside its valid domain.
        """
        RangeValidator.require_positive_int(sequence_length, "sequence_length", minimum=1)
        effective_window = cls.effective_causal_window(
            causal_window=causal_window,
            num_sweeps=num_sweeps,
            arity=arity,
        )
        past_window = effective_window - 1
        naive_elements = sequence_length * past_window
        direct_elements = sequence_length * num_sweeps * (arity - 1)
        return naive_elements / direct_elements

    @staticmethod
    def value_window_unfold_bytes(
        batch_size: int,
        sequence_length: int,
        feature_dim: int,
        causal_window: int,
        bytes_per_element: int = 2,
    ) -> int:
        """Compute bytes required to materialize a 4D sliding window tensor.

        Models ``(batch_size, sequence_length, causal_window, feature_dim)`` allocation
        size in bytes for dense value or coordinate window scans.

        Args:
            batch_size: Batch size ``B >= 1`` in sequences.
            sequence_length: Context length ``N >= 1`` in tokens.
            feature_dim: Per-token feature width (e.g., ``d_model`` or ``place_dim``).
            causal_window: Causal lookback span ``W >= 1`` in tokens.
            bytes_per_element: Element storage width in bytes (default ``2`` for bfloat16).

        Returns:
            Materialized 4D window size in bytes.

        Raises:
            ValueError: If any integer argument is non-positive or a boolean.
        """
        RangeValidator.require_positive_int(batch_size, "batch_size", minimum=1)
        RangeValidator.require_positive_int(sequence_length, "sequence_length", minimum=1)
        RangeValidator.require_positive_int(feature_dim, "feature_dim", minimum=1)
        RangeValidator.require_positive_int(causal_window, "causal_window", minimum=1)
        RangeValidator.require_positive_int(
            bytes_per_element, "bytes_per_element", minimum=1
        )
        return batch_size * sequence_length * causal_window * feature_dim * bytes_per_element

    @classmethod
    def routing_workspace_bytes(
        cls,
        batch_size: int,
        sequence_length: int,
        d_model: int,
        place_dim: int,
        causal_window: int,
        num_sweeps: int,
        arity: int,
        is_zero_unfold: bool = True,
        bytes_per_element: int = 2,
    ) -> int:
        """Compute per-layer routing workspace memory in bytes for zero-unfold vs 4D unfold.

        Zero-unfold routing materializes only the ``(B, N, W_eff, place_dim)`` coordinate
        scan buffer and the gathered ``(B, N, A*(k-1), d_model + place_dim)`` tensors,
        whereas naive 4D unfold additionally materializes ``(B, N, W_eff, d_model)``.

        Args:
            batch_size: Batch size ``B >= 1`` in sequences.
            sequence_length: Context length ``N >= 1`` in tokens.
            d_model: Hidden value dimension ``d >= 1``.
            place_dim: Spherical placement dimension ``m >= 1``.
            causal_window: Nominal causal window ``W >= 2`` in tokens.
            num_sweeps: Number of causal routing sweeps ``A >= 1``.
            arity: Contraction arity ``k >= 2``.
            is_zero_unfold: When True, exclude the 4D ``(B, N, W_eff, d_model)`` unfold.
            bytes_per_element: Element storage width in bytes (default ``2`` for bfloat16).

        Returns:
            Total routing workspace memory in bytes.

        Raises:
            ValueError: If any numeric bound fails or ``is_zero_unfold`` is not a bool.
        """
        RangeValidator.require_positive_int(batch_size, "batch_size", minimum=1)
        RangeValidator.require_positive_int(sequence_length, "sequence_length", minimum=1)
        RangeValidator.require_positive_int(d_model, "d_model", minimum=1)
        RangeValidator.require_positive_int(place_dim, "place_dim", minimum=1)
        RangeValidator.require_positive_int(
            bytes_per_element, "bytes_per_element", minimum=1
        )
        if not isinstance(is_zero_unfold, bool):
            raise ValueError("is_zero_unfold must be a boolean.")

        effective_window = cls.effective_causal_window(
            causal_window=causal_window,
            num_sweeps=num_sweeps,
            arity=arity,
        )
        coord_scan_bytes = cls.value_window_unfold_bytes(
            batch_size=batch_size,
            sequence_length=sequence_length,
            feature_dim=place_dim,
            causal_window=effective_window,
            bytes_per_element=bytes_per_element,
        )
        gathered_bytes = (
            batch_size
            * sequence_length
            * num_sweeps
            * (arity - 1)
            * (d_model + place_dim)
            * bytes_per_element
        )
        if is_zero_unfold:
            return coord_scan_bytes + gathered_bytes

        naive_value_bytes = cls.value_window_unfold_bytes(
            batch_size=batch_size,
            sequence_length=sequence_length,
            feature_dim=d_model,
            causal_window=effective_window,
            bytes_per_element=bytes_per_element,
        )
        return coord_scan_bytes + gathered_bytes + naive_value_bytes

    @classmethod
    def kv_cache_bytes_per_sequence(
        cls,
        config: ModelConfig,
        sequence_length: int,
        bytes_per_element: int = 2,
    ) -> int:
        """Compute autoregressive decoding KV-cache and ring-buffer bytes for one sequence.

        Global RoPE-MHSA layers store ``2 * sequence_length * d_model`` elements;
        sliding-window RoPE layers store ``2 * min(W, sequence_length) * d_model`` elements;
        higher-order SCHR and dilated layers store only projected values ``u_t`` and
        spherical coordinates ``p_t`` over ``min(past_window, sequence_length)`` slots.

        Args:
            config: Validated model configuration.
            sequence_length: Active context length ``N >= 1`` in tokens.
            bytes_per_element: Element storage width in bytes (default ``2`` for bfloat16).

        Returns:
            Total autoregressive cache footprint in bytes across all ``config.n_layers``.

        Raises:
            ValueError: If ``sequence_length`` or ``bytes_per_element`` is invalid.
        """
        RangeValidator.require_positive_int(sequence_length, "sequence_length", minimum=1)
        RangeValidator.require_positive_int(
            bytes_per_element, "bytes_per_element", minimum=1
        )
        d_model = config.d_model
        place_dim = config.router.place_dim
        effective_window = cls.effective_causal_window(
            causal_window=config.router.causal_window,
            num_sweeps=config.router.num_sweeps,
            arity=config.router.arity,
        )
        past_window = effective_window - 1
        window_tokens = min(config.router.causal_window, sequence_length)
        ho_tokens = min(past_window, sequence_length)

        h_r = config.effective_router_heads()
        head_dim = d_model // config.n_heads
        h_attn = config.n_heads // 2
        d_attn = h_attn * head_dim
        d_router = h_r * head_dim

        global_layer_bytes = 2 * sequence_length * d_model * bytes_per_element
        sliding_layer_bytes = 2 * window_tokens * d_model * bytes_per_element
        higher_order_layer_bytes = ho_tokens * (d_model + h_r * place_dim) * bytes_per_element
        headsplit_layer_bytes = (
            2 * sequence_length * d_attn + ho_tokens * (d_router + h_r * place_dim)
        ) * bytes_per_element

        total_bytes = 0
        for layer_idx in range(config.n_layers):
            if config.is_headsplit_layer(layer_idx):
                total_bytes += headsplit_layer_bytes
            elif config.is_sliding_window_layer(layer_idx):
                total_bytes += sliding_layer_bytes
            elif config.is_higher_order_layer(layer_idx):
                total_bytes += higher_order_layer_bytes
            else:
                total_bytes += global_layer_bytes
        return total_bytes
