"""Analytical parameter matching, FLOPs/token scaling, and HBM gather traffic."""

from __future__ import annotations

# standard library imports
from dataclasses import replace

# project library imports
from schr.config import ModelConfig, RangeValidator, RoutingArchitecture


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
    ) -> int:
        """Count learnable parameters in a single attention or higher-order mixer block.

        Args:
            config: Validated model configuration.
            is_higher_order: Whether the block is a higher-order router rather than RoPE-MHSA.

        Returns:
            Exact scalar parameter count of the mixer module.
        """
        d_model = config.d_model
        if not is_higher_order:
            return 4 * d_model * d_model

        arity = config.router.arity
        place_dim = config.router.place_dim
        num_sweeps = config.router.num_sweeps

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
            mixer_params = cls.layer_mixer_params(config, is_higher_order=is_ho)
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

    @classmethod
    def forward_flops_per_token(
        cls,
        config: ModelConfig,
        sequence_length: int,
    ) -> float:
        """Compute theoretical forward FLOPs per token (multiply-add = 2 FLOPs).

        Accounts for layer-wise RoPE-MHSA vs SCHR-CP convex-hull or SCHR-Simplicial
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

        mlp_flops = 6.0 * d_model * mlp_h
        rope_layer_flops = 8.0 * (d_model * d_model) + 2.0 * sequence_length * d_model

        distance_scan_flops = (
            0.0
            if config.architecture.uses_fixed_dilated_window()
            else 4.0 * num_sweeps * eff_window * place_dim
        )
        spherical_hull_layer_flops = (
            6.0 * (d_model * d_model)
            + 2.0 * d_model * place_dim
            + distance_scan_flops
            + 2.0 * num_sweeps * arity * place_dim * q_dirs
            + 2.0 * num_sweeps * (arity + 1) * d_model
        )
        simplicial_layer_flops = (
            spherical_hull_layer_flops
            + 6.0 * num_sweeps * (arity - 1) * d_model
            + 4.0 * num_sweeps * (arity - 1) * eff_window * place_dim
        )

        total_flops = 0.0
        for layer_idx in range(config.n_layers):
            if not config.is_higher_order_layer(layer_idx):
                mixer_flops = rope_layer_flops
            elif config.architecture.uses_simplicial_spacetime():
                mixer_flops = simplicial_layer_flops
            else:
                mixer_flops = spherical_hull_layer_flops
            total_flops += mixer_flops + mlp_flops
        return total_flops

    @staticmethod
    def unfold_gather_element_ratio(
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
            sequence_length: Sequence length N >= 1.
            causal_window: Nominal causal window W >= 2.
            num_sweeps: Number of causal sweeps A >= 1.
            arity: Contraction arity k >= 2.

        Returns:
            Ratio ``(N * w_past) / (N * A * (k - 1))``.

        Raises:
            ValueError: If any argument is outside its valid domain.
        """
        RangeValidator.require_positive_int(sequence_length, "sequence_length", minimum=1)
        RangeValidator.require_positive_int(causal_window, "causal_window", minimum=2)
        RangeValidator.require_positive_int(num_sweeps, "num_sweeps", minimum=1)
        RangeValidator.require_positive_int(arity, "arity", minimum=2)

        effective_window = max(
            causal_window,
            (arity - 1) * (2 ** max(num_sweeps - 1, 0)) + 1,
        )
        past_window = effective_window - 1
        naive_elements = sequence_length * past_window
        direct_elements = sequence_length * num_sweeps * (arity - 1)
        return naive_elements / direct_elements
