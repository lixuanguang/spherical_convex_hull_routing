"""PyTorch neural modules for Spherical Convex-Hull Routing (SCHR)."""

from __future__ import annotations

# standard library imports
import math
from typing import TYPE_CHECKING

# third party imports
if TYPE_CHECKING:
    import torch
    from torch import nn
    from torch.nn import functional as nn_functional
    import triton
    import triton.language as tl

    _ModuleBase = nn.Module
else:
    try:
        import torch
        from torch import nn
        from torch.nn import functional as nn_functional

        _ModuleBase = nn.Module
    except ImportError:
        torch = None
        nn = None
        nn_functional = None

        class _MissingTorchModule:
            """Placeholder module base raising MissingDependencyError when PyTorch is absent."""

            def __init__(self) -> None:
                """Fail immediately with installation instructions if PyTorch is missing."""
                NeuralDependencyGuard.require_torch()

        _ModuleBase = _MissingTorchModule

    try:
        import triton
        import triton.language as tl
    except ImportError:
        triton = None
        tl = None

# project library imports
from schr.complexity import ArchitectureCostAnalyzer
from schr.config import (
    GeometricPricingMode,
    MissingDependencyError,
    ModelConfig,
    RangeValidator,
    RoutingArchitecture,
    SphericalRouterConfig,
    WireTelemetry,
)
from schr.geometry import SudakovFerniqueCalibrator


class NeuralDependencyGuard:
    """Runtime dependency check for optional PyTorch neural layer execution."""

    INSTALL_HINT: str = (
        "PyTorch is required to instantiate or execute `schr.neural` modules. "
        "Install with `pip install torch` or `pip install 'schr[torch]'`."
    )

    @staticmethod
    def is_torch_available() -> bool:
        """Return True if PyTorch is importable in the active Python environment.

        Returns:
            True when ``torch`` and ``torch.nn`` are available at runtime.
        """
        return torch is not None and nn is not None and nn_functional is not None

    @staticmethod
    def is_triton_available() -> bool:
        """Return True if OpenAI Triton is importable in the active Python environment.

        Returns:
            True when ``triton`` and ``triton.language`` are available at runtime.
        """
        return triton is not None and tl is not None

    @classmethod
    def require_torch(cls) -> None:
        """Ensure PyTorch is available before constructing neural modules.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
        """
        if not cls.is_torch_available():
            raise MissingDependencyError(cls.INSTALL_HINT)


class RMSNorm(_ModuleBase):
    """Root Mean Square Layer Normalization computed in FP32 for numeric stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize RMSNorm scale weights.

        Args:
            dim: Feature dimension to normalize across.
            eps: Small positive denominator stabilizer.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If ``dim < 1`` or ``eps <= 0``.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(dim, "dim", minimum=1)
        RangeValidator.require_finite_float(eps, "eps", minimum=0.0, is_strict_min=True)
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input tensor by its root-mean-square activation magnitude.

        Args:
            x: Input tensor of shape ``(..., dim)``.

        Returns:
            Normalized and rescaled tensor matching ``x`` shape and dtype.
        """
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight.to(x.dtype)


class PerHeadRMSNorm(_ModuleBase):
    """Per-head Root Mean Square Layer Normalization with independent head scales."""

    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        """Initialize independent per-head RMSNorm scale weights.

        Args:
            num_heads: Number of independent product-sphere heads.
            head_dim: Feature dimension per head.
            eps: Small positive denominator stabilizer.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If dimensions or ``eps`` are invalid.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(num_heads, "num_heads", minimum=1)
        RangeValidator.require_positive_int(head_dim, "head_dim", minimum=1)
        RangeValidator.require_finite_float(eps, "eps", minimum=0.0, is_strict_min=True)
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``(batch, num_heads, seq_len, head_dim)`` across ``head_dim``.

        Args:
            x: Input tensor of shape ``(batch, num_heads, seq_len, head_dim)``.

        Returns:
            Normalized and rescaled tensor matching ``x`` shape and dtype.
        """
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale = self.weight.to(x.dtype).view(1, self.num_heads, 1, self.head_dim)
        return normed.to(x.dtype) * scale


class SimplicialContractionDispatcher:
    """Fused vs reference full-simplicial message contraction over arity roles."""

    @staticmethod
    def contract(
        tilde_u: torch.Tensor,
        role_gates: torch.Tensor,
        cp_weights: torch.Tensor,
        all_valid: torch.Tensor,
        can_use_triton_kernel: bool = True,
    ) -> torch.Tensor:
        """Contract lower faces and top simplex face along the role axis ``dim=-2``.

        When ``can_use_triton_kernel`` is True, executes an unrolled register-friendly
        multiplicative chain across ``role_idx`` in ``tilde_u.dtype`` without
        materializing intermediate role-axis tensors, enabling TorchInductor/Triton
        single-kernel fusion.

        Args:
            tilde_u: Relative-lag rotated role vectors ``(..., num_roles, head_dim)``.
            role_gates: Broadcastable role gate tensor ``(..., num_roles, head_dim)``.
            cp_weights: Broadcastable top-face CP weights ``(..., head_dim)``.
            all_valid: Broadcastable validity indicator ``(..., 1)`` in ``tilde_u.dtype``.
            can_use_triton_kernel: Use fused unrolled contraction when True.

        Returns:
            Contracted simplex message tensor of shape ``(..., head_dim)`` in ``tilde_u.dtype``.
        """
        target_dtype = tilde_u.dtype
        gates = role_gates.to(target_dtype)
        weights = cp_weights.to(target_dtype)
        valid_mask = all_valid.to(target_dtype)
        if not can_use_triton_kernel:
            role_u = tilde_u * gates
            all_faces = torch.prod(1.0 + role_u, dim=-2) - 1.0
            top_face = tilde_u.prod(dim=-2) * weights
            return all_faces + valid_mask * top_face

        num_roles = tilde_u.size(-2)
        u_zero = tilde_u.select(-2, 0)
        g_zero = gates.select(-2, 0)
        face_acc = 1.0 + u_zero * g_zero
        top_acc = u_zero
        for role_idx in range(1, num_roles):
            u_role = tilde_u.select(-2, role_idx)
            g_role = gates.select(-2, role_idx)
            face_acc = face_acc * (1.0 + u_role * g_role)
            top_acc = top_acc * u_role
        return (face_acc - 1.0) + valid_mask * (top_acc * weights)


class _LayerDecodeState:
    """Mutable per-layer cache buffers for incremental autoregressive decoding."""

    def __init__(
        self,
        layer_kind: str,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        u_ring: torch.Tensor | None = None,
        p_ring: torch.Tensor | None = None,
        ring_capacity: int = 0,
    ) -> None:
        """Initialize per-layer decoding buffers and step cursor."""
        self.layer_kind = layer_kind
        self.step: int = 0
        self.k_cache = k_cache
        self.v_cache = v_cache
        self.u_ring = u_ring
        self.p_ring = p_ring
        self.ring_capacity = ring_capacity

    def allocated_bytes(self) -> int:
        """Return total allocated byte footprint of all cache tensors in this layer."""
        total = 0
        for tensor in (self.k_cache, self.v_cache, self.u_ring, self.p_ring):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total

    def active_bytes(self) -> int:
        """Return active populated cache byte footprint at the current decode step."""
        total = 0
        if self.k_cache is not None and self.v_cache is not None:
            if self.layer_kind == "sliding_rope":
                active_kv = min(self.step, self.ring_capacity)
                per_slot = self.k_cache.size(0) * self.k_cache.size(1) * self.k_cache.size(3)
                total += 2 * active_kv * per_slot * self.k_cache.element_size()
            else:
                total += self.k_cache.numel() * self.k_cache.element_size()
                total += self.v_cache.numel() * self.v_cache.element_size()
        if self.u_ring is not None and self.p_ring is not None:
            active_ring = min(self.step, self.ring_capacity)
            if self.ring_capacity > 0:
                u_slot = (self.u_ring.numel() // self.ring_capacity) * self.u_ring.element_size()
                p_slot = (self.p_ring.numel() // self.ring_capacity) * self.p_ring.element_size()
                total += active_ring * (u_slot + p_slot)
        return total


class AutoregressiveDecodeCache:
    """Incremental KV-cache and O(1) rolling ring-buffer cache for autoregressive decoding."""

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        layer_states: list[_LayerDecodeState],
    ) -> None:
        """Initialize an autoregressive decoding cache across transformer layers.

        Args:
            batch_size: Number of sequences decoded in parallel.
            max_seq_len: Rotary/context length hint for the decoding session.
            layer_states: Ordered list of per-layer decode state buffers.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If batch size or max_seq_len are invalid.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(batch_size, "batch_size", minimum=1)
        RangeValidator.require_positive_int(max_seq_len, "max_seq_len", minimum=1)
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.layer_states = layer_states

    @property
    def seq_len(self) -> int:
        """Return the active decoded sequence length across layers."""
        if not self.layer_states:
            return 0
        return max(state.step for state in self.layer_states)

    def layer_state(self, layer_idx: int) -> _LayerDecodeState:
        """Return the mutable decode buffer state for ``layer_idx``."""
        if layer_idx < 0 or layer_idx >= len(self.layer_states):
            raise ValueError(
                f"layer_idx ({layer_idx}) must lie in [0, {len(self.layer_states) - 1}]."
            )
        return self.layer_states[layer_idx]

    def allocated_cache_bytes(self) -> int:
        """Return total allocated byte size of all KV and ring buffers in this cache."""
        return sum(state.allocated_bytes() for state in self.layer_states)

    def active_cache_bytes(self) -> int:
        """Return byte size of populated KV and ring-buffer slots at current step."""
        return sum(state.active_bytes() for state in self.layer_states)


class SwiGLUFeedForward(_ModuleBase):
    """Gated SwiGLU feed-forward block with bias-free linear projections."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        """Initialize SwiGLU gate, up, and down projection matrices.

        Args:
            d_model: Input and output model hidden dimension.
            hidden_dim: Intermediate gated projection dimension.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If dimensions are less than 1.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(d_model, "d_model", minimum=1)
        RangeValidator.require_positive_int(hidden_dim, "hidden_dim", minimum=1)
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU transformation ``w_down(silu(w_gate(x)) * w_up(x))``.

        Args:
            x: Input tensor of shape ``(batch, seq_len, d_model)``.

        Returns:
            Output tensor of identical shape.
        """
        return self.w_down(nn_functional.silu(self.w_gate(x)) * self.w_up(x))


class RoPECausalAttention(_ModuleBase):
    """Standard causal multi-head self-attention with rotary position embeddings."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int = 4096,
    ) -> None:
        """Initialize QKV/O projections and cached rotary cosine/sine tables.

        Args:
            d_model: Hidden dimension divisible by ``n_heads``.
            n_heads: Number of attention heads.
            max_seq_len: Maximum precomputed rotary sequence cache length.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If dimensions are invalid or ``head_dim`` is odd.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(d_model, "d_model", minimum=2)
        RangeValidator.require_positive_int(n_heads, "n_heads", minimum=1)
        RangeValidator.require_positive_int(max_seq_len, "max_seq_len", minimum=1)
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE.")

        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        cos_table, sin_table = self._build_rotary_tables(
            seq_len=max_seq_len,
            head_dim=self.head_dim,
            device=self.qkv.weight.device,
        )
        self.register_buffer("cos_cached", cos_table, persistent=False)
        self.register_buffer("sin_cached", sin_table, persistent=False)

    @staticmethod
    def _build_rotary_tables(
        seq_len: int,
        head_dim: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct non-persistent rotary cosine and sine tables of length ``seq_len``."""
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]

    @classmethod
    def ensure_rotary_cache(
        cls,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
        seq_len: int,
        head_dim: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extend cached rotary tables dynamically when sequence length or device changes.

        Args:
            cos_cached: Cached cosine rotary tensor of shape ``(1, 1, cache_len, head_dim)``.
            sin_cached: Cached sine rotary tensor of shape ``(1, 1, cache_len, head_dim)``.
            seq_len: Required minimum sequence length in tokens.
            head_dim: Per-head feature dimension (must be even).
            device: Target PyTorch device.

        Returns:
            Tuple ``(cos_table, sin_table)`` covering at least ``seq_len`` tokens on ``device``.
        """
        if cos_cached.size(2) < seq_len or cos_cached.device != device:
            return cls._build_rotary_tables(
                seq_len=seq_len,
                head_dim=head_dim,
                device=device,
            )
        return cos_cached, sin_cached

    @classmethod
    def project_rotary_qkv(
        cls,
        qkv_layer: nn.Linear,
        n_heads: int,
        head_dim: int,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project QKV heads and apply rotary embeddings for causal self-attention.

        Args:
            qkv_layer: Combined linear QKV projection layer.
            n_heads: Number of attention heads.
            head_dim: Per-head feature dimension.
            cos_cached: Cached cosine rotary table of shape ``(1, 1, cache_len, head_dim)``.
            sin_cached: Cached sine rotary table of shape ``(1, 1, cache_len, head_dim)``.
            x: Input hidden states of shape ``(batch, seq_len, d_model)``.

        Returns:
            Tuple ``(q, k, v)`` of shape ``(batch, n_heads, seq_len, head_dim)``.
        """
        batch_size, seq_len, _ = x.shape
        q, k, v = qkv_layer(x).chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)

        cos = cos_cached[:, :, :seq_len, :].to(q.dtype)
        sin = sin_cached[:, :, :seq_len, :].to(q.dtype)
        q = cls.apply_rotary_embedding(q, cos, sin)
        k = cls.apply_rotary_embedding(k, cos, sin)
        return q, k, v

    @staticmethod
    def apply_rotary_embedding(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Rotate interleaved feature pairs using precomputed cosine and sine tables.

        Args:
            x: Tensor whose last dimension is even.
            cos: Broadcastable cosine phase tensor.
            sin: Broadcastable sine phase tensor.

        Returns:
            Phase-rotated tensor of the same shape and dtype as ``x``.
        """
        x_even, x_odd = x[..., ::2], x[..., 1::2]
        rotated = torch.stack([-x_odd, x_even], dim=-1).flatten(-2)
        return (x * cos) + (rotated * sin)

    @staticmethod
    def scaled_dot_product_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """Compute scaled dot-product attention using PyTorch SDPA when available.

        Args:
            query: Query tensor ``(batch, heads, q_len, head_dim)``.
            key: Key tensor ``(batch, heads, k_len, head_dim)``.
            value: Value tensor ``(batch, heads, k_len, head_dim)``.
            attn_mask: Optional boolean or additive attention mask.
            is_causal: Whether to apply an autoregressive lower-triangular mask.

        Returns:
            Attention output tensor ``(batch, heads, q_len, head_dim)``.
        """
        if hasattr(nn_functional, "scaled_dot_product_attention"):
            return nn_functional.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attn_mask,
                is_causal=is_causal,
            )
        scale = 1.0 / math.sqrt(query.size(-1))
        scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        if is_causal:
            q_len = query.size(-2)
            k_len = key.size(-2)
            causal_mask = torch.tril(
                torch.ones((q_len, k_len), device=query.device, dtype=torch.bool),
                diagonal=k_len - q_len,
            )
            scores = scores.masked_fill(~causal_mask, float("-inf"))
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask
        weights = nn_functional.softmax(scores.float(), dim=-1).to(query.dtype)
        return torch.matmul(weights, value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute causal Flash/SDPA multi-head attention with RoPE.

        Args:
            x: Input tensor of shape ``(batch, seq_len, d_model)``.

        Returns:
            Attention output tensor of shape ``(batch, seq_len, d_model)``.
        """
        batch_size, seq_len, d_model = x.shape
        self.cos_cached, self.sin_cached = self.ensure_rotary_cache(
            cos_cached=self.cos_cached,
            sin_cached=self.sin_cached,
            seq_len=seq_len,
            head_dim=self.head_dim,
            device=x.device,
        )
        q, k, v = self.project_rotary_qkv(
            qkv_layer=self.qkv,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            cos_cached=self.cos_cached,
            sin_cached=self.sin_cached,
            x=x,
        )

        y = self.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.w_o(y.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model))

    def forward_step(
        self,
        x_step: torch.Tensor,
        cache: AutoregressiveDecodeCache,
        layer_idx: int,
    ) -> torch.Tensor:
        """Decode one autoregressive token step using the layer KV-cache.

        Args:
            x_step: Single-token hidden state of shape ``(batch, 1, d_model)``.
            cache: Mutable autoregressive decoding cache.
            layer_idx: Zero-based transformer block index.

        Returns:
            Attention output tensor of shape ``(batch, 1, d_model)``.

        Raises:
            ValueError: If ``x_step`` does not have sequence length 1.
        """
        if x_step.ndim != 3 or x_step.size(1) != 1:
            raise ValueError(f"forward_step expects (batch, 1, d_model), got {x_step.shape}.")
        batch_size, _, d_model = x_step.shape
        state = cache.layer_state(layer_idx)
        pos_t = state.step
        self.cos_cached, self.sin_cached = self.ensure_rotary_cache(
            cos_cached=self.cos_cached,
            sin_cached=self.sin_cached,
            seq_len=pos_t + 1,
            head_dim=self.head_dim,
            device=x_step.device,
        )
        q, k, v = self.qkv(x_step).chunk(3, dim=-1)
        q = q.view(batch_size, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, 1, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, 1, self.n_heads, self.head_dim).transpose(1, 2)
        cos = self.cos_cached[:, :, pos_t : pos_t + 1, :].to(q.dtype)
        sin = self.sin_cached[:, :, pos_t : pos_t + 1, :].to(q.dtype)
        q = self.apply_rotary_embedding(q, cos, sin)
        k = self.apply_rotary_embedding(k, cos, sin)

        if state.k_cache is None or state.v_cache is None:
            state.k_cache = k
            state.v_cache = v
        else:
            state.k_cache = torch.cat([state.k_cache, k], dim=2)
            state.v_cache = torch.cat([state.v_cache, v], dim=2)
        state.step = pos_t + 1

        y = self.scaled_dot_product_attention(q, state.k_cache, state.v_cache, is_causal=False)
        return self.w_o(y.transpose(1, 2).contiguous().view(batch_size, 1, d_model))


class SlidingWindowRoPECausalAttention(_ModuleBase):
    """Strictly causal sliding-window multi-head self-attention with RoPE.

    Enforces point-in-time causality ``0 <= i - j < window_size`` so query position ``i``
    attends exclusively to key positions ``j`` with ``j <= i`` and ``i - j < window_size``.
    """

    MAX_PREBUILT_MASK_LEN: int = 4096

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int = 128,
        max_seq_len: int = 4096,
    ) -> None:
        """Initialize QKV/O projections, rotary caches, and causal sliding-window mask.

        Args:
            d_model: Hidden dimension divisible by ``n_heads``.
            n_heads: Number of attention heads.
            window_size: Inclusive causal lookback span ``W >= 1`` (``0 <= i - j < W``).
            max_seq_len: Maximum precomputed rotary sequence cache length.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If dimensions or window bounds are invalid.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(d_model, "d_model", minimum=2)
        RangeValidator.require_positive_int(n_heads, "n_heads", minimum=1)
        RangeValidator.require_positive_int(window_size, "window_size", minimum=1)
        RangeValidator.require_positive_int(max_seq_len, "max_seq_len", minimum=1)
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE.")

        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        cos_table, sin_table = RoPECausalAttention._build_rotary_tables(
            seq_len=max_seq_len,
            head_dim=self.head_dim,
            device=self.qkv.weight.device,
        )
        self.register_buffer("cos_cached", cos_table, persistent=False)
        self.register_buffer("sin_cached", sin_table, persistent=False)

        init_mask_len = min(max_seq_len, self.MAX_PREBUILT_MASK_LEN)
        mask_table = self._build_window_mask(
            seq_len=init_mask_len,
            window_size=self.window_size,
            device=self.qkv.weight.device,
        )
        self.register_buffer("window_mask_cached", mask_table, persistent=False)

    @staticmethod
    def _build_window_mask(
        seq_len: int,
        window_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Construct boolean causal sliding-window mask enforcing ``0 <= i - j < window_size``."""
        positions = torch.arange(seq_len, device=device)
        rel_dist = positions.unsqueeze(1) - positions.unsqueeze(0)
        return (rel_dist >= 0) & (rel_dist < window_size)

    def _ensure_window_mask(self, seq_len: int, device: torch.device) -> None:
        """Extend cached causal sliding-window mask when extrapolating past cached length."""
        if (
            self.window_mask_cached.size(0) < seq_len
            or self.window_mask_cached.device != device
        ):
            self.window_mask_cached = self._build_window_mask(
                seq_len=seq_len,
                window_size=self.window_size,
                device=device,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal sliding-window SDPA multi-head attention with RoPE.

        Args:
            x: Input tensor of shape ``(batch, seq_len, d_model)``.

        Returns:
            Attention output tensor of shape ``(batch, seq_len, d_model)``.
        """
        batch_size, seq_len, d_model = x.shape
        self.cos_cached, self.sin_cached = RoPECausalAttention.ensure_rotary_cache(
            cos_cached=self.cos_cached,
            sin_cached=self.sin_cached,
            seq_len=seq_len,
            head_dim=self.head_dim,
            device=x.device,
        )
        q, k, v = RoPECausalAttention.project_rotary_qkv(
            qkv_layer=self.qkv,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            cos_cached=self.cos_cached,
            sin_cached=self.sin_cached,
            x=x,
        )
        if seq_len <= self.window_size:
            y = RoPECausalAttention.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            self._ensure_window_mask(seq_len=seq_len, device=x.device)
            attn_mask = self.window_mask_cached[:seq_len, :seq_len]
            y = RoPECausalAttention.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=False,
            )
        return self.w_o(y.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model))

    def forward_step(
        self,
        x_step: torch.Tensor,
        cache: AutoregressiveDecodeCache,
        layer_idx: int,
    ) -> torch.Tensor:
        """Decode one token step using a rolling KV ring buffer of size ``window_size``.

        Args:
            x_step: Single-token hidden state of shape ``(batch, 1, d_model)``.
            cache: Mutable autoregressive decoding cache.
            layer_idx: Zero-based transformer block index.

        Returns:
            Attention output tensor of shape ``(batch, 1, d_model)``.

        Raises:
            ValueError: If ``x_step`` does not have sequence length 1.
        """
        if x_step.ndim != 3 or x_step.size(1) != 1:
            raise ValueError(f"forward_step expects (batch, 1, d_model), got {x_step.shape}.")
        batch_size, _, d_model = x_step.shape
        state = cache.layer_state(layer_idx)
        pos_t = state.step
        self.cos_cached, self.sin_cached = RoPECausalAttention.ensure_rotary_cache(
            cos_cached=self.cos_cached,
            sin_cached=self.sin_cached,
            seq_len=pos_t + 1,
            head_dim=self.head_dim,
            device=x_step.device,
        )
        q, k, v = self.qkv(x_step).chunk(3, dim=-1)
        q = q.view(batch_size, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, 1, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, 1, self.n_heads, self.head_dim).transpose(1, 2)
        cos = self.cos_cached[:, :, pos_t : pos_t + 1, :].to(q.dtype)
        sin = self.sin_cached[:, :, pos_t : pos_t + 1, :].to(q.dtype)
        q = RoPECausalAttention.apply_rotary_embedding(q, cos, sin)
        k = RoPECausalAttention.apply_rotary_embedding(k, cos, sin)

        win = self.window_size
        if state.k_cache is None or state.v_cache is None:
            state.ring_capacity = win
            state.k_cache = torch.zeros(
                (batch_size, self.n_heads, win, self.head_dim),
                device=x_step.device,
                dtype=k.dtype,
            )
            state.v_cache = torch.zeros(
                (batch_size, self.n_heads, win, self.head_dim),
                device=x_step.device,
                dtype=v.dtype,
            )
        slot = pos_t % win
        state.k_cache[:, :, slot : slot + 1, :] = k
        state.v_cache[:, :, slot : slot + 1, :] = v
        state.step = pos_t + 1

        if pos_t + 1 <= win:
            k_win = state.k_cache[:, :, : pos_t + 1, :]
            v_win = state.v_cache[:, :, : pos_t + 1, :]
        else:
            next_slot = (pos_t + 1) % win
            if next_slot == 0:
                k_win = state.k_cache
                v_win = state.v_cache
            else:
                k_win = torch.cat(
                    [state.k_cache[:, :, next_slot:, :], state.k_cache[:, :, :next_slot, :]],
                    dim=2,
                )
                v_win = torch.cat(
                    [state.v_cache[:, :, next_slot:, :], state.v_cache[:, :, :next_slot, :]],
                    dim=2,
                )
        y = RoPECausalAttention.scaled_dot_product_attention(q, k_win, v_win, is_causal=False)
        return self.w_o(y.transpose(1, 2).contiguous().view(batch_size, 1, d_model))


class SphericalHullRouter(_ModuleBase):
    """SCHR-CP: isotropic spherical convex-hull CP router with zero-unfold direct gather."""

    def __init__(
        self,
        d_model: int,
        config: SphericalRouterConfig | None = None,
    ) -> None:
        """Initialize spherical placement, CP factor weights, and quadrature buffers.

        Args:
            d_model: Hidden dimension and CP tensor rank.
            config: Optional router configuration; uses defaults if omitted.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If ``d_model < 2``.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(d_model, "d_model", minimum=2)
        router_cfg = config if config is not None else SphericalRouterConfig()
        super().__init__()

        self.d_model = d_model
        self.arity = router_cfg.arity
        self.rank = d_model
        self.place_dim = router_cfg.place_dim
        self.num_sweeps = router_cfg.num_sweeps
        self.causal_window = router_cfg.causal_window
        self.pricing_mode = router_cfg.pricing_mode
        self.is_fixed_dilated = router_cfg.is_fixed_dilated
        self.is_zero_tau = router_cfg.is_zero_tau
        self.is_naive_unfold = router_cfg.is_naive_unfold

        self.w_pos = nn.Linear(d_model, self.place_dim, bias=False)
        self.w_u = nn.Linear(d_model, self.rank, bias=False)
        self.w_q = nn.Linear(d_model, self.rank, bias=False)
        self.w_o = nn.Linear(self.rank, d_model, bias=False)

        self.u_norm = RMSNorm(self.rank)
        self.post_norm = RMSNorm(self.rank)
        self.cp_weights = nn.Parameter(torch.ones(self.rank))

        if self.is_zero_tau:
            init_raw_tau = -30.0
        else:
            init_raw_tau = math.log(math.expm1(max(router_cfg.init_tau, 1e-4)))
        self.raw_tau = nn.Parameter(
            torch.tensor(init_raw_tau, dtype=torch.float32),
            requires_grad=not (self.is_fixed_dilated or self.is_zero_tau),
        )
        self.time_anchor_weight = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

        gen = torch.Generator().manual_seed(42)
        self.raw_metric_scales = nn.Parameter(
            torch.randn(self.num_sweeps, self.place_dim, generator=gen) * 0.4,
            requires_grad=not self.is_fixed_dilated,
        )

        dirs = self.build_quadrature_directions(self.place_dim, router_cfg.num_width_dirs)
        self.register_buffer("unit_dirs", dirs)
        self.c_m = math.exp(
            math.lgamma(0.5 * self.place_dim)
            - 0.5 * math.log(math.pi)
            - math.lgamma(0.5 * (self.place_dim + 1.0))
        )

        pe = self._build_pos_anchor(
            seq_len=router_cfg.max_seq_len,
            place_dim=self.place_dim,
            device=self.w_pos.weight.device,
        )
        self.register_buffer("pos_anchor", pe, persistent=False)

        self.is_recording_wire_telemetry = False
        self.last_wire_telemetry: WireTelemetry | None = None

    @staticmethod
    def _build_pos_anchor(
        seq_len: int,
        place_dim: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Build sinusoidal spherical position anchors of shape ``(seq_len, place_dim)``."""
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(-1)
        div = torch.exp(
            torch.arange(0, place_dim, 2, device=device, dtype=torch.float32)
            * (-math.log(512.0) / place_dim)
        )
        pe = torch.zeros((seq_len, place_dim), device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: place_dim // 2])
        return pe

    def _ensure_pos_anchor(self, seq_len: int, device: torch.device) -> None:
        """Extend cached sinusoidal spherical anchors when extrapolating beyond cache."""
        if self.pos_anchor.size(0) < seq_len or self.pos_anchor.device != device:
            self.pos_anchor = self._build_pos_anchor(
                seq_len=seq_len,
                place_dim=self.place_dim,
                device=device,
            )

    @staticmethod
    def build_quadrature_directions(place_dim: int, num_dirs: int = 64) -> torch.Tensor:
        """Construct orthogonalized spherical probe directions of shape (place_dim, num_dirs).

        Args:
            place_dim: Ambient Euclidean sphere dimension m >= 2.
            num_dirs: Number of directional width probes.

        Returns:
            Unit-norm column matrix of shape ``(place_dim, num_dirs)``.
        """
        if place_dim == 2:
            angles = torch.arange(num_dirs, dtype=torch.float32) * (math.pi / num_dirs)
            return torch.stack([torch.cos(angles), torch.sin(angles)], dim=0)
        gen = torch.Generator().manual_seed(42)
        blocks = []
        n_blocks = (num_dirs + place_dim - 1) // place_dim
        for _ in range(n_blocks):
            q_mat, _ = torch.linalg.qr(torch.randn(place_dim, place_dim, generator=gen))
            blocks.append(q_mat)
        return torch.cat(blocks, dim=1)[:, :num_dirs].contiguous()

    def spherical_coords_at(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Map token states starting at ``start_pos`` onto sqrt(m) * S^{m-1}.

        Args:
            x: Input hidden states of shape ``(batch, seq_len, d_model)``.
            start_pos: Zero-based sequence offset for the first token in ``x``.

        Returns:
            Spherical coordinates of shape ``(batch, seq_len, place_dim)``.
        """
        seq_len = x.shape[1]
        self._ensure_pos_anchor(seq_len=start_pos + seq_len, device=x.device)
        anchor = self.pos_anchor[start_pos : start_pos + seq_len].unsqueeze(0)
        raw = self.w_pos(x).float() + self.time_anchor_weight.float() * anchor.float()
        return nn_functional.normalize(raw, p=2, dim=-1) * math.sqrt(self.place_dim)

    def spherical_coords(self, x: torch.Tensor) -> torch.Tensor:
        """Map token states onto sqrt(m) * S^{m-1} with causal sinusoidal anchor.

        Args:
            x: Input hidden states of shape ``(batch, seq_len, d_model)``.

        Returns:
            Spherical coordinates of shape ``(batch, seq_len, place_dim)``.
        """
        return self.spherical_coords_at(x, start_pos=0)

    def normalized_mean_width(self, coords: torch.Tensor) -> torch.Tensor:
        """Estimate Sudakov-Fernique calibrated mean width W_bar(S) of simplex vertices.

        Args:
            coords: Vertex coordinates of shape ``(..., arity, place_dim)``.

        Returns:
            Normalized mean width tensor of shape ``(...,)``.
        """
        proj = torch.matmul(coords, self.unit_dirs.float())
        widths = proj.amax(dim=-2) - proj.amin(dim=-2)
        return widths.mean(dim=-1) / self.c_m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute causal k-way spherical convex-hull CP routing.

        Args:
            x: Input tensor of shape ``(batch, seq_len, d_model)``.

        Returns:
            Routed output tensor of shape ``(batch, seq_len, d_model)``.
        """
        batch_size, seq_len, _ = x.shape
        m_dim, rank, arity, num_sweeps = (
            self.place_dim,
            self.rank,
            self.arity,
            self.num_sweeps,
        )
        w_eff = max(self.causal_window, (arity - 1) * (2 ** max(num_sweeps - 1, 0)) + 1)
        w_past = w_eff - 1

        coords = self.spherical_coords(x)
        u = self.u_norm(self.w_u(x))
        q = self.w_q(x)

        coords_pad = nn_functional.pad(coords, (0, 0, w_past, 0), value=0.0)
        time_pad = torch.arange(-w_past, seq_len, device=x.device)
        c_win = coords_pad.unfold(1, w_eff, 1).transpose(-1, -2)
        t_win = time_pad.unfold(0, w_eff, 1)
        c_past = c_win[:, :, :-1, :]
        past_valid = (t_win[:, :-1] >= 0).view(1, 1, seq_len, w_past)

        metric_scales = nn_functional.softplus(self.raw_metric_scales.float())
        sqrt_scales = metric_scales.sqrt().view(1, num_sweeps, 1, 1, m_dim)

        if self.is_fixed_dilated:
            idx_list = []
            for sweep_idx in range(num_sweeps):
                stride = 2**sweep_idx
                offsets = [w_past - 1 - b * stride for b in range(arity - 1)]
                idx_list.append(torch.tensor(offsets, device=x.device))
            topk_idx = (
                torch.stack(idx_list, dim=0)
                .view(1, num_sweeps, 1, arity - 1)
                .expand(batch_size, num_sweeps, seq_len, arity - 1)
            )
        else:
            with torch.no_grad():
                diff_sq = (coords.unsqueeze(2) - c_past).pow(2)
                dist = torch.einsum("bnwm,am->banw", diff_sq, metric_scales)
                dist = dist.masked_fill(~past_valid, float("inf"))
                _, topk_idx = torch.topk(dist, k=arity - 1, dim=-1, largest=False)

        valid_nbr = torch.gather(
            past_valid.expand(batch_size, num_sweeps, seq_len, w_past),
            dim=-1,
            index=topk_idx,
        )
        flat_idx = topk_idx.permute(0, 2, 1, 3).reshape(
            batch_size, seq_len, num_sweeps * (arity - 1)
        )

        if self.is_naive_unfold:
            u_pad = nn_functional.pad(u, (0, 0, w_past, 0), value=1.0)
            u_past = u_pad.unfold(1, w_eff, 1).transpose(-1, -2)[:, :, :-1, :]
            nbr_coords = (
                torch.gather(
                    c_past,
                    dim=2,
                    index=flat_idx.unsqueeze(-1).expand(
                        batch_size, seq_len, num_sweeps * (arity - 1), m_dim
                    ),
                )
                .view(batch_size, seq_len, num_sweeps, arity - 1, m_dim)
                .permute(0, 2, 1, 3, 4)
            )
            nbr_u = (
                torch.gather(
                    u_past,
                    dim=2,
                    index=flat_idx.unsqueeze(-1).expand(
                        batch_size, seq_len, num_sweeps * (arity - 1), rank
                    ),
                )
                .view(batch_size, seq_len, num_sweeps, arity - 1, rank)
                .permute(0, 2, 1, 3, 4)
            )
        else:
            n_idx = torch.arange(seq_len, device=x.device).view(1, seq_len, 1)
            seq_idx_flat = (n_idx + flat_idx - w_past).clamp(0, seq_len - 1).reshape(
                batch_size, seq_len * num_sweeps * (arity - 1)
            )
            nbr_coords = (
                torch.gather(
                    coords,
                    dim=1,
                    index=seq_idx_flat.unsqueeze(-1).expand(
                        batch_size, seq_len * num_sweeps * (arity - 1), m_dim
                    ),
                )
                .view(batch_size, seq_len, num_sweeps, arity - 1, m_dim)
                .permute(0, 2, 1, 3, 4)
            )
            nbr_u = (
                torch.gather(
                    u,
                    dim=1,
                    index=seq_idx_flat.unsqueeze(-1).expand(
                        batch_size, seq_len * num_sweeps * (arity - 1), rank
                    ),
                )
                .view(batch_size, seq_len, num_sweeps, arity - 1, rank)
                .permute(0, 2, 1, 3, 4)
            )

        c_self_exp = coords.unsqueeze(1).unsqueeze(-2)
        nbr_coords = torch.where(valid_nbr.unsqueeze(-1), nbr_coords, c_self_exp)
        nbr_u = torch.where(valid_nbr.unsqueeze(-1), nbr_u, torch.ones_like(nbr_u))

        simplex_raw = torch.cat(
            [c_self_exp.expand(batch_size, num_sweeps, seq_len, 1, m_dim), nbr_coords],
            dim=-2,
        )
        simplex_scaled = simplex_raw if self.is_fixed_dilated else simplex_raw * sqrt_scales
        mean_width = self.normalized_mean_width(simplex_scaled)

        msg_i = nbr_u.float().prod(dim=-2) * self.cp_weights.float()
        summary = msg_i * u.float().unsqueeze(1)

        tau = (
            0.0
            if (self.is_fixed_dilated or self.is_zero_tau)
            else nn_functional.softplus(self.raw_tau.float())
        )
        logits = (q.float().unsqueeze(1) * summary).sum(dim=-1) / math.sqrt(rank) - tau * mean_width
        gamma = nn_functional.softmax(logits, dim=1)

        if self.is_recording_wire_telemetry:
            with torch.no_grad():
                active_mask = (torch.arange(seq_len, device=x.device) >= arity).float().view(
                    1, 1, seq_len
                )
                denom = active_mask.expand(batch_size, 1, seq_len).sum().clamp_min(1.0)
                mw_spherical = self.normalized_mean_width(simplex_raw)
                p_diff = simplex_raw.unsqueeze(-2) - simplex_raw.unsqueeze(-3)
                pairwise_sum = 0.5 * torch.linalg.norm(p_diff, dim=-1).sum(dim=(-1, -2))
                hull_c = (
                    (gamma * mw_spherical).sum(dim=1, keepdim=True) * active_mask
                ).sum() / denom
                pair_c = (
                    (gamma * pairwise_sum).sum(dim=1, keepdim=True) * active_mask
                ).sum() / denom
                self.last_wire_telemetry = WireTelemetry(
                    hull_cost=float(hull_c.item()),
                    pairwise_cost=float(pair_c.item()),
                    wire_ratio=float((pair_c / hull_c.clamp_min(1e-6)).item()),
                )

        routed = (gamma.unsqueeze(-1) * msg_i).sum(dim=1).to(x.dtype)
        return self.w_o(self.post_norm(routed))

    def forward_step(
        self,
        x_step: torch.Tensor,
        cache: AutoregressiveDecodeCache,
        layer_idx: int,
    ) -> torch.Tensor:
        """Decode one token step using a fixed-size ``(u_ring, p_ring)`` ring buffer.

        Args:
            x_step: Single-token hidden state of shape ``(batch, 1, d_model)``.
            cache: Mutable autoregressive decoding cache.
            layer_idx: Zero-based transformer block index.

        Returns:
            Routed output tensor of shape ``(batch, 1, d_model)``.

        Raises:
            ValueError: If ``x_step`` does not have sequence length 1.
        """
        if x_step.ndim != 3 or x_step.size(1) != 1:
            raise ValueError(f"forward_step expects (batch, 1, d_model), got {x_step.shape}.")
        batch_size, _, _ = x_step.shape
        m_dim, rank, arity, num_sweeps = (
            self.place_dim,
            self.rank,
            self.arity,
            self.num_sweeps,
        )
        w_eff = max(self.causal_window, (arity - 1) * (2 ** max(num_sweeps - 1, 0)) + 1)
        w_past = w_eff - 1
        num_roles = arity - 1

        state = cache.layer_state(layer_idx)
        pos_t = state.step
        if state.u_ring is None or state.p_ring is None:
            state.ring_capacity = w_past
            state.u_ring = torch.zeros(
                (batch_size, w_past, rank),
                device=x_step.device,
                dtype=x_step.dtype,
            )
            state.p_ring = torch.zeros(
                (batch_size, w_past, m_dim),
                device=x_step.device,
                dtype=x_step.dtype,
            )

        coords_t = self.spherical_coords_at(x_step, start_pos=pos_t).squeeze(1)
        u_t = self.u_norm(self.w_u(x_step)).squeeze(1)
        q_t = self.w_q(x_step).squeeze(1)

        metric_scales = nn_functional.softplus(self.raw_metric_scales.float())
        sqrt_scales = metric_scales.sqrt().view(1, num_sweeps, 1, m_dim)

        n_past = min(pos_t, w_past)
        if n_past == 0:
            nbr_coords = coords_t.view(batch_size, 1, 1, m_dim).expand(
                batch_size, num_sweeps, num_roles, m_dim
            )
            nbr_u = torch.ones(
                (batch_size, num_sweeps, num_roles, rank),
                device=x_step.device,
                dtype=x_step.dtype,
            )
        else:
            slot = pos_t % w_past
            if pos_t < w_past:
                p_hist = state.p_ring[:, :n_past, :].float()
                ring_offset = 0
            elif slot == 0:
                p_hist = state.p_ring.float()
                ring_offset = 0
            else:
                p_hist = torch.cat(
                    [state.p_ring[:, slot:, :], state.p_ring[:, :slot, :]], dim=1
                ).float()
                ring_offset = slot

            if n_past < w_past:
                pad_len = w_past - n_past
                pad_coords = torch.zeros(
                    (batch_size, pad_len, m_dim),
                    device=x_step.device,
                    dtype=torch.float32,
                )
                c_past = torch.cat([pad_coords, p_hist], dim=1)
                past_valid = torch.cat(
                    [
                        torch.zeros((1, pad_len), device=x_step.device, dtype=torch.bool),
                        torch.ones((1, n_past), device=x_step.device, dtype=torch.bool),
                    ],
                    dim=1,
                ).view(1, 1, w_past)
            else:
                c_past = p_hist
                past_valid = torch.ones((1, 1, w_past), device=x_step.device, dtype=torch.bool)

            if self.is_fixed_dilated:
                idx_list = []
                for sweep_idx in range(num_sweeps):
                    stride = 2**sweep_idx
                    offsets = [w_past - 1 - b * stride for b in range(num_roles)]
                    idx_list.append(torch.tensor(offsets, device=x_step.device))
                topk_idx = (
                    torch.stack(idx_list, dim=0)
                    .view(1, num_sweeps, num_roles)
                    .expand(batch_size, num_sweeps, num_roles)
                )
            else:
                with torch.no_grad():
                    diff_sq = (coords_t.unsqueeze(1) - c_past).pow(2)
                    dist = torch.einsum("bwm,am->baw", diff_sq, metric_scales)
                    dist = dist.masked_fill(~past_valid, float("inf"))
                    _, topk_idx = torch.topk(dist, k=num_roles, dim=-1, largest=False)

            valid_nbr = torch.gather(
                past_valid.expand(batch_size, num_sweeps, w_past),
                dim=-1,
                index=topk_idx,
            )
            nbr_coords = torch.gather(
                c_past.unsqueeze(1).expand(batch_size, num_sweeps, w_past, m_dim),
                dim=2,
                index=topk_idx.unsqueeze(-1).expand(batch_size, num_sweeps, num_roles, m_dim),
            )
            ring_slots = (topk_idx - (w_past - n_past) + ring_offset).clamp(0, w_past - 1)
            if pos_t >= w_past:
                ring_slots = (topk_idx + ring_offset) % w_past
            flat_slots = ring_slots.reshape(batch_size, num_sweeps * num_roles)
            nbr_u = torch.gather(
                state.u_ring,
                dim=1,
                index=flat_slots.unsqueeze(-1).expand(batch_size, num_sweeps * num_roles, rank),
            ).view(batch_size, num_sweeps, num_roles, rank)

            c_self_exp = coords_t.view(batch_size, 1, 1, m_dim)
            nbr_coords = torch.where(valid_nbr.unsqueeze(-1), nbr_coords, c_self_exp)
            nbr_u = torch.where(valid_nbr.unsqueeze(-1), nbr_u, torch.ones_like(nbr_u))

        write_slot = pos_t % w_past
        state.u_ring[:, write_slot, :] = u_t
        state.p_ring[:, write_slot, :] = coords_t.to(x_step.dtype)
        state.step = pos_t + 1

        c_self_exp = coords_t.view(batch_size, 1, 1, m_dim).expand(batch_size, num_sweeps, 1, m_dim)
        simplex_raw = torch.cat([c_self_exp, nbr_coords], dim=-2)
        simplex_scaled = simplex_raw if self.is_fixed_dilated else simplex_raw * sqrt_scales
        mean_width = self.normalized_mean_width(simplex_scaled)

        msg_i = nbr_u.float().prod(dim=-2) * self.cp_weights.float()
        summary = msg_i * u_t.float().unsqueeze(1)
        tau = (
            0.0
            if (self.is_fixed_dilated or self.is_zero_tau)
            else nn_functional.softplus(self.raw_tau.float())
        )
        logits = (q_t.float().unsqueeze(1) * summary).sum(dim=-1) / math.sqrt(rank) - (
            tau * mean_width
        )
        gamma = nn_functional.softmax(logits, dim=1)
        routed = (gamma.unsqueeze(-1) * msg_i).sum(dim=1).to(x_step.dtype).unsqueeze(1)
        return self.w_o(self.post_norm(routed))


class RoleRotatedSimplicialRouter(_ModuleBase):
    """SCHR-Simplicial: Cayley SO(m) role-rotated causal spacetime full-simplicial router."""

    def __init__(
        self,
        d_model: int,
        config: SphericalRouterConfig | None = None,
    ) -> None:
        """Initialize Cayley role generators, log-lag horizons, and group-homomorphism RoPE.

        Args:
            d_model: Hidden dimension (must be even for relative-lag RoPE).
            config: Optional router configuration; uses defaults if omitted.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If ``d_model < 2`` or odd.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(d_model, "d_model", minimum=2)
        if d_model % 2 != 0:
            raise ValueError(f"d_model ({d_model}) must be even for relative-lag RoPE.")
        router_cfg = config if config is not None else SphericalRouterConfig()
        super().__init__()

        self.d_model = d_model
        self.arity = router_cfg.arity
        self.rank = d_model
        self.place_dim = router_cfg.place_dim
        self.num_sweeps = router_cfg.num_sweeps
        self.causal_window = router_cfg.causal_window
        self.pricing_mode = router_cfg.pricing_mode
        self.is_zero_tau = router_cfg.is_zero_tau
        self.is_calibrated_pricing = router_cfg.is_calibrated_pricing
        self.can_use_triton_kernel = router_cfg.can_use_triton_kernel

        self.w_pos = nn.Linear(d_model, self.place_dim, bias=False)
        self.w_u = nn.Linear(d_model, self.rank, bias=False)
        self.w_q = nn.Linear(d_model, self.rank, bias=False)
        self.w_o = nn.Linear(self.rank, d_model, bias=False)

        self.u_norm = RMSNorm(self.rank)
        self.post_norm = RMSNorm(self.rank)

        num_roles = self.arity - 1
        role_init = 1.0 / math.sqrt(max(num_roles, 1))
        self.role_gates = nn.Parameter(torch.full((num_roles, self.rank), role_init))
        self.cp_weights = nn.Parameter(torch.full((self.rank,), 0.5))
        self.self_gate = nn.Parameter(torch.full((self.rank,), 0.5))

        init_raw_tau = (
            -30.0
            if self.is_zero_tau
            else math.log(math.expm1(max(router_cfg.init_tau, 1e-4)))
        )
        self.raw_tau = nn.Parameter(
            torch.tensor(init_raw_tau, dtype=torch.float32),
            requires_grad=not self.is_zero_tau,
        )

        gen = torch.Generator().manual_seed(42)
        self.raw_metric_scales = nn.Parameter(
            torch.randn(self.num_sweeps, self.place_dim, generator=gen) * 0.35
        )
        self.raw_role_skew = nn.Parameter(
            torch.randn(num_roles, self.place_dim, self.place_dim, generator=gen) * 0.15
        )

        base_lambdas = (2.4, 0.55, 0.12, 0.008)
        lam_vals = [
            base_lambdas[idx] if idx < len(base_lambdas) else 0.05
            for idx in range(self.num_sweeps)
        ]
        raw_lams = [math.log(math.expm1(max(val, 1e-4))) for val in lam_vals]
        self.raw_time_lambdas = nn.Parameter(
            torch.tensor(raw_lams, dtype=torch.float32),
            requires_grad=False,
        )

        self.pricing_scale: float = (
            self.pairwise_calibration_factor(self.arity)
            if (
                self.is_calibrated_pricing
                and self.pricing_mode == GeometricPricingMode.EXACT_MEAN_PAIRWISE
            )
            else 1.0
        )

        dirs = SphericalHullRouter.build_quadrature_directions(
            self.place_dim, router_cfg.num_width_dirs
        )
        self.register_buffer("unit_dirs", dirs)
        self.c_m = math.exp(
            math.lgamma(0.5 * self.place_dim)
            - 0.5 * math.log(math.pi)
            - math.lgamma(0.5 * (self.place_dim + 1.0))
        )

        w_eff_init = max(self.causal_window, num_roles * (2 ** max(self.num_sweeps - 1, 0)) + 1)
        max_lag_len = max(router_cfg.max_seq_len, w_eff_init)
        pos_cos, pos_sin = self.build_pos_rotary_tables(
            seq_len=max_lag_len,
            dim=self.rank,
            device=self.w_pos.weight.device,
        )
        self.register_buffer("pos_cos_cached", pos_cos, persistent=False)
        self.register_buffer("pos_sin_cached", pos_sin, persistent=False)

        pair_indices = torch.triu_indices(self.arity, self.arity, offset=1)
        self.register_buffer("pair_i", pair_indices[0], persistent=False)
        self.register_buffer("pair_j", pair_indices[1], persistent=False)

        self.is_recording_wire_telemetry = False
        self.last_wire_telemetry: WireTelemetry | None = None

    @staticmethod
    def pairwise_calibration_factor(arity: int) -> float:
        """Compute Sudakov-Fernique calibration factor matching pairwise distance to hull width."""
        if hasattr(SudakovFerniqueCalibrator, "pairwise_to_hull_scale_factor"):
            return float(SudakovFerniqueCalibrator.pairwise_to_hull_scale_factor(arity))
        return (0.5 * arity * (arity - 1)) / SudakovFerniqueCalibrator.regular_simplex_wire_ratio(
            arity
        )

    @staticmethod
    def build_pos_rotary_tables(
        seq_len: int,
        dim: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build positive-position rotary cosine and sine tables of shape ``(seq_len, dim)``."""
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
        )
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
        return emb.cos(), emb.sin()

    @classmethod
    def ensure_pos_rotary_tables(
        cls,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
        seq_len: int,
        dim: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extend cached position rotary tables dynamically when length or device changes."""
        if cos_cached.size(0) < seq_len or cos_cached.device != device:
            return cls.build_pos_rotary_tables(seq_len=seq_len, dim=dim, device=device)
        return cos_cached, sin_cached

    def cayley_role_rotations(self, device: torch.device) -> torch.Tensor:
        """Compute SO(m) orthogonal role rotations R_s = (I + S_s)^{-1}(I - S_s).

        Args:
            device: Target PyTorch device.

        Returns:
            Rotation matrices of shape ``(arity - 1, place_dim, place_dim)``.
        """
        raw_skew = self.raw_role_skew.float()
        skew = 0.5 * (raw_skew - raw_skew.transpose(-1, -2))
        eye = torch.eye(self.place_dim, device=device, dtype=torch.float32).unsqueeze(0)
        return torch.linalg.solve(eye + skew, eye - skew)

    def spherical_coords(self, x: torch.Tensor) -> torch.Tensor:
        """Project token representations onto sqrt(m) * S^{m-1}.

        Args:
            x: Input hidden states of shape ``(batch, seq_len, d_model)``.

        Returns:
            Spherical coordinates of shape ``(batch, seq_len, place_dim)``.
        """
        return nn_functional.normalize(self.w_pos(x).float(), p=2, dim=-1) * math.sqrt(
            self.place_dim
        )

    def normalized_mean_width(self, coords: torch.Tensor) -> torch.Tensor:
        """Estimate Sudakov-Fernique normalized convex-hull mean width W_bar(S).

        Args:
            coords: Vertex coordinates of shape ``(..., arity, place_dim)``.

        Returns:
            Normalized mean width tensor of shape ``(...,)``.
        """
        proj = torch.matmul(coords, self.unit_dirs.float())
        widths = proj.amax(dim=-2) - proj.amin(dim=-2)
        return widths.mean(dim=-1) / self.c_m

    def exact_mean_pairwise_distance(self, coords: torch.Tensor) -> torch.Tensor:
        """Compute exact NaN-safe mean Euclidean distance across k*(k-1)/2 pairs.

        Clamps squared pair differences at ``1e-12`` before taking square roots so
        coincident boundary vertices yield finite zero gradients during backpropagation.

        Args:
            coords: Vertex coordinates of shape ``(..., arity, place_dim)``.

        Returns:
            Mean pairwise Euclidean distance tensor of shape ``(...,)``.
        """
        diff = coords[..., self.pair_i, :] - coords[..., self.pair_j, :]
        return diff.pow(2).sum(dim=-1).clamp_min(1e-12).sqrt().mean(dim=-1)

    def _effective_tau(self) -> torch.Tensor | float:
        """Return effective pricing temperature (zero when ``is_zero_tau`` is True)."""
        if self.is_zero_tau:
            return 0.0
        return (
            nn_functional.softplus(self.raw_tau.float())
            * math.sqrt(4.0 / self.place_dim)
            * self.pricing_scale
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute role-rotated causal spacetime full-simplicial routing.

        Args:
            x: Input tensor of shape ``(batch, seq_len, d_model)``.

        Returns:
            Routed output tensor of shape ``(batch, seq_len, d_model)``.
        """
        batch_size, seq_len, _ = x.shape
        m_dim, rank, arity, num_sweeps = (
            self.place_dim,
            self.rank,
            self.arity,
            self.num_sweeps,
        )
        num_roles = arity - 1
        w_eff = max(self.causal_window, num_roles * (2 ** max(num_sweeps - 1, 0)) + 1)
        w_past = w_eff - 1

        coords = self.spherical_coords(x)
        role_rots = self.cayley_role_rotations(x.device)
        rot_coords = torch.einsum("shm,bnm->bsnh", role_rots, coords)

        u = self.u_norm(self.w_u(x))
        q = self.w_q(x)
        self.pos_cos_cached, self.pos_sin_cached = self.ensure_pos_rotary_tables(
            cos_cached=self.pos_cos_cached,
            sin_cached=self.pos_sin_cached,
            seq_len=seq_len,
            dim=rank,
            device=x.device,
        )
        cos_pos = self.pos_cos_cached[:seq_len].to(u.dtype)
        sin_pos = self.pos_sin_cached[:seq_len].to(u.dtype)
        u_pos = RoPECausalAttention.apply_rotary_embedding(
            u, cos_pos.unsqueeze(0), sin_pos.unsqueeze(0)
        )

        metric_scales = nn_functional.softplus(self.raw_metric_scales.float())
        sqrt_scales = metric_scales.sqrt().view(1, num_sweeps, 1, 1, m_dim)
        time_lambdas = nn_functional.softplus(self.raw_time_lambdas.float()).view(
            1, num_sweeps, 1, 1, 1
        )

        time_pad = torch.arange(-w_past, seq_len, device=x.device)
        t_win = time_pad.unfold(0, w_eff, 1)
        past_valid = (t_win[:, :-1] >= 0).view(1, 1, seq_len, w_past)

        with torch.no_grad():
            rot_pad = nn_functional.pad(rot_coords, (0, 0, w_past, 0), value=0.0)
            rot_past = rot_pad.unfold(2, w_eff, 1).transpose(-1, -2)[:, :, :, :-1, :]
            diff_sq = (coords.view(batch_size, 1, seq_len, 1, m_dim) - rot_past).pow(2)
            dist = torch.einsum("bsnwm,am->basnw", diff_sq, metric_scales)

            lags_vec = torch.arange(w_past, 0, -1, device=x.device, dtype=torch.float32)
            log_lags = torch.log1p(lags_vec).view(1, 1, 1, 1, w_past)
            dist = dist + time_lambdas * log_lags
            dist = dist.masked_fill(~past_valid.unsqueeze(2), float("inf"))

            chosen = []
            used_mask = torch.zeros(
                (batch_size, num_sweeps, seq_len, w_past),
                dtype=torch.bool,
                device=x.device,
            )
            for role_idx in range(num_roles):
                dist_role = dist[:, :, role_idx, :, :].masked_fill(used_mask, float("inf"))
                idx_role = dist_role.argmin(dim=-1, keepdim=True)
                chosen.append(idx_role)
                used_mask.scatter_(-1, idx_role, True)
            topk_idx = torch.cat(chosen, dim=-1)

        valid_nbr = torch.gather(
            past_valid.expand(batch_size, num_sweeps, seq_len, w_past),
            dim=-1,
            index=topk_idx,
        )
        flat_idx = topk_idx.permute(0, 2, 1, 3).reshape(
            batch_size, seq_len, num_sweeps * num_roles
        )
        n_idx = torch.arange(seq_len, device=x.device).view(1, seq_len, 1)
        seq_idx_flat = (n_idx + flat_idx - w_past).clamp(0, seq_len - 1).reshape(
            batch_size, seq_len * num_sweeps * num_roles
        )

        nbr_coords_raw = (
            torch.gather(
                coords,
                dim=1,
                index=seq_idx_flat.unsqueeze(-1).expand(
                    batch_size, seq_len * num_sweeps * num_roles, m_dim
                ),
            )
            .view(batch_size, seq_len, num_sweeps, num_roles, m_dim)
            .permute(0, 2, 1, 3, 4)
        )
        nbr_coords_rot = torch.einsum("shm,bansm->bansh", role_rots, nbr_coords_raw)

        nbr_u_pos = (
            torch.gather(
                u_pos,
                dim=1,
                index=seq_idx_flat.unsqueeze(-1).expand(
                    batch_size, seq_len * num_sweeps * num_roles, rank
                ),
            )
            .view(batch_size, seq_len, num_sweeps, num_roles, rank)
            .permute(0, 2, 1, 3, 4)
        )
        tilde_u = RoPECausalAttention.apply_rotary_embedding(
            nbr_u_pos,
            cos_pos.view(1, 1, seq_len, 1, rank),
            (-sin_pos).view(1, 1, seq_len, 1, rank),
        )
        tilde_u = tilde_u.masked_fill(~valid_nbr.unsqueeze(-1), 0.0)

        c_self_exp = coords.unsqueeze(1).unsqueeze(-2)
        nbr_coords_raw = torch.where(valid_nbr.unsqueeze(-1), nbr_coords_raw, c_self_exp)
        nbr_coords_rot = torch.where(valid_nbr.unsqueeze(-1), nbr_coords_rot, c_self_exp)

        simplex_raw = torch.cat(
            [c_self_exp.expand(batch_size, num_sweeps, seq_len, 1, m_dim), nbr_coords_raw],
            dim=-2,
        )
        simplex_role = torch.cat(
            [c_self_exp.expand(batch_size, num_sweeps, seq_len, 1, m_dim), nbr_coords_rot],
            dim=-2,
        )
        scaled_simplex = simplex_role * sqrt_scales
        if self.pricing_mode == GeometricPricingMode.EXACT_MEAN_PAIRWISE:
            pricing_cost = self.exact_mean_pairwise_distance(scaled_simplex)
        else:
            pricing_cost = self.normalized_mean_width(scaled_simplex)

        all_valid = valid_nbr.all(dim=-1, keepdim=True).to(x.dtype)
        msg_i = SimplicialContractionDispatcher.contract(
            tilde_u=tilde_u,
            role_gates=self.role_gates.view(1, 1, 1, num_roles, rank),
            cp_weights=self.cp_weights,
            all_valid=all_valid,
            can_use_triton_kernel=self.can_use_triton_kernel,
        )
        anchor_mod = (1.0 + self.self_gate.to(x.dtype) * u).unsqueeze(1)
        summary = msg_i * anchor_mod

        tau_eff = self._effective_tau()
        logits = (q.unsqueeze(1) * summary).sum(dim=-1, dtype=torch.float32) / math.sqrt(rank) - (
            tau_eff * pricing_cost
        )
        gamma = nn_functional.softmax(logits, dim=1)

        if self.is_recording_wire_telemetry:
            with torch.no_grad():
                active_mask = (torch.arange(seq_len, device=x.device) >= arity).float().view(
                    1, 1, seq_len
                )
                denom = active_mask.expand(batch_size, 1, seq_len).sum().clamp_min(1.0)
                mw_phys = self.normalized_mean_width(simplex_raw)
                mw_role_unscaled = self.normalized_mean_width(simplex_role)
                r_diff = simplex_role.unsqueeze(-2) - simplex_role.unsqueeze(-3)
                role_pair_sum = 0.5 * torch.linalg.norm(r_diff, dim=-1).sum(dim=(-1, -2))
                hull_c = (
                    (gamma * mw_role_unscaled).sum(dim=1, keepdim=True) * active_mask
                ).sum() / denom
                pair_c = (
                    (gamma * role_pair_sum).sum(dim=1, keepdim=True) * active_mask
                ).sum() / denom
                phys_hull_c = (
                    (gamma * mw_phys).sum(dim=1, keepdim=True) * active_mask
                ).sum() / denom
                self.last_wire_telemetry = WireTelemetry(
                    hull_cost=float(hull_c.item()),
                    pairwise_cost=float(pair_c.item()),
                    wire_ratio=float((pair_c / hull_c.clamp_min(1e-6)).item()),
                    physical_hull_cost=float(phys_hull_c.item()),
                )

        routed = (gamma.to(x.dtype).unsqueeze(-1) * msg_i).sum(dim=1)
        return self.w_o(self.post_norm(routed))

    def forward_step(
        self,
        x_step: torch.Tensor,
        cache: AutoregressiveDecodeCache,
        layer_idx: int,
    ) -> torch.Tensor:
        """Decode one token step using a fixed-size ``(u_ring, p_ring)`` ring buffer.

        Args:
            x_step: Single-token hidden state of shape ``(batch, 1, d_model)``.
            cache: Mutable autoregressive decoding cache.
            layer_idx: Zero-based transformer block index.

        Returns:
            Routed output tensor of shape ``(batch, 1, d_model)``.

        Raises:
            ValueError: If ``x_step`` does not have sequence length 1.
        """
        if x_step.ndim != 3 or x_step.size(1) != 1:
            raise ValueError(f"forward_step expects (batch, 1, d_model), got {x_step.shape}.")
        batch_size, _, _ = x_step.shape
        m_dim, rank, arity, num_sweeps = (
            self.place_dim,
            self.rank,
            self.arity,
            self.num_sweeps,
        )
        num_roles = arity - 1
        w_eff = max(self.causal_window, num_roles * (2 ** max(num_sweeps - 1, 0)) + 1)
        w_past = w_eff - 1

        state = cache.layer_state(layer_idx)
        pos_t = state.step
        if state.u_ring is None or state.p_ring is None:
            state.ring_capacity = w_past
            state.u_ring = torch.zeros(
                (batch_size, w_past, rank),
                device=x_step.device,
                dtype=x_step.dtype,
            )
            state.p_ring = torch.zeros(
                (batch_size, w_past, m_dim),
                device=x_step.device,
                dtype=x_step.dtype,
            )

        coords_t = self.spherical_coords(x_step).squeeze(1)
        role_rots = self.cayley_role_rotations(x_step.device)
        u_t = self.u_norm(self.w_u(x_step)).squeeze(1)
        q_t = self.w_q(x_step).squeeze(1)

        self.pos_cos_cached, self.pos_sin_cached = self.ensure_pos_rotary_tables(
            cos_cached=self.pos_cos_cached,
            sin_cached=self.pos_sin_cached,
            seq_len=pos_t + 1,
            dim=rank,
            device=x_step.device,
        )
        cos_t = self.pos_cos_cached[pos_t : pos_t + 1].to(u_t.dtype)
        sin_t = self.pos_sin_cached[pos_t : pos_t + 1].to(u_t.dtype)
        u_pos_t = RoPECausalAttention.apply_rotary_embedding(u_t, cos_t, sin_t)

        metric_scales = nn_functional.softplus(self.raw_metric_scales.float())
        sqrt_scales = metric_scales.sqrt().view(1, num_sweeps, 1, m_dim)
        time_lambdas = nn_functional.softplus(self.raw_time_lambdas.float()).view(
            1, num_sweeps, 1, 1
        )

        n_past = min(pos_t, w_past)
        if n_past == 0:
            nbr_coords_rot = coords_t.view(batch_size, 1, 1, m_dim).expand(
                batch_size, num_sweeps, num_roles, m_dim
            )
            tilde_u = torch.zeros(
                (batch_size, num_sweeps, num_roles, rank),
                device=x_step.device,
                dtype=x_step.dtype,
            )
            valid_nbr = torch.zeros(
                (batch_size, num_sweeps, num_roles),
                device=x_step.device,
                dtype=torch.bool,
            )
        else:
            slot = pos_t % w_past
            if pos_t < w_past:
                p_hist = state.p_ring[:, :n_past, :].float()
                ring_offset = 0
            elif slot == 0:
                p_hist = state.p_ring.float()
                ring_offset = 0
            else:
                p_hist = torch.cat(
                    [state.p_ring[:, slot:, :], state.p_ring[:, :slot, :]], dim=1
                ).float()
                ring_offset = slot

            with torch.no_grad():
                rot_hist = torch.einsum("shm,bwm->bswh", role_rots, p_hist)
                diff_sq = (coords_t.view(batch_size, 1, 1, m_dim) - rot_hist).pow(2)
                dist = torch.einsum("bswm,am->basw", diff_sq, metric_scales)
                lags_vec = torch.arange(n_past, 0, -1, device=x_step.device, dtype=torch.float32)
                dist = dist + time_lambdas * torch.log1p(lags_vec).view(1, 1, 1, n_past)

                chosen = []
                valid_roles = []
                used_mask = torch.zeros(
                    (batch_size, num_sweeps, n_past),
                    dtype=torch.bool,
                    device=x_step.device,
                )
                for role_idx in range(num_roles):
                    avail = ~used_mask
                    has_avail = avail.any(dim=-1, keepdim=True)
                    dist_role = dist[:, :, role_idx, :].masked_fill(used_mask, float("inf"))
                    idx_role = dist_role.argmin(dim=-1, keepdim=True)
                    chosen.append(idx_role)
                    valid_roles.append(has_avail)
                    used_mask = used_mask | (
                        torch.zeros_like(used_mask).scatter_(-1, idx_role, True) & has_avail
                    )
                topk_idx = torch.cat(chosen, dim=-1)
                valid_nbr = torch.cat(valid_roles, dim=-1)

            ring_slots = (topk_idx + ring_offset) % w_past if pos_t >= w_past else topk_idx
            flat_slots = ring_slots.reshape(batch_size, num_sweeps * num_roles)
            nbr_coords_raw = torch.gather(
                p_hist.unsqueeze(1).expand(batch_size, num_sweeps, n_past, m_dim),
                dim=2,
                index=topk_idx.unsqueeze(-1).expand(batch_size, num_sweeps, num_roles, m_dim),
            )
            nbr_coords_rot = torch.einsum("shm,basm->bash", role_rots, nbr_coords_raw)
            nbr_u_pos = torch.gather(
                state.u_ring,
                dim=1,
                index=flat_slots.unsqueeze(-1).expand(batch_size, num_sweeps * num_roles, rank),
            ).view(batch_size, num_sweeps, num_roles, rank)
            tilde_u = RoPECausalAttention.apply_rotary_embedding(
                nbr_u_pos,
                cos_t.view(1, 1, 1, rank),
                (-sin_t).view(1, 1, 1, rank),
            )
            tilde_u = tilde_u.masked_fill(~valid_nbr.unsqueeze(-1), 0.0)
            c_self_exp = coords_t.view(batch_size, 1, 1, m_dim)
            nbr_coords_rot = torch.where(valid_nbr.unsqueeze(-1), nbr_coords_rot, c_self_exp)

        write_slot = pos_t % w_past
        state.u_ring[:, write_slot, :] = u_pos_t
        state.p_ring[:, write_slot, :] = coords_t.to(x_step.dtype)
        state.step = pos_t + 1

        c_self_exp = coords_t.view(batch_size, 1, 1, m_dim).expand(batch_size, num_sweeps, 1, m_dim)
        simplex_role = torch.cat([c_self_exp, nbr_coords_rot], dim=-2)
        scaled_simplex = simplex_role * sqrt_scales
        if self.pricing_mode == GeometricPricingMode.EXACT_MEAN_PAIRWISE:
            pricing_cost = self.exact_mean_pairwise_distance(scaled_simplex)
        else:
            pricing_cost = self.normalized_mean_width(scaled_simplex)

        all_valid = valid_nbr.all(dim=-1, keepdim=True).to(x_step.dtype)
        msg_i = SimplicialContractionDispatcher.contract(
            tilde_u=tilde_u,
            role_gates=self.role_gates.view(1, 1, num_roles, rank),
            cp_weights=self.cp_weights,
            all_valid=all_valid,
            can_use_triton_kernel=self.can_use_triton_kernel,
        )
        anchor_mod = (1.0 + self.self_gate.to(x_step.dtype) * u_t).unsqueeze(1)
        summary = msg_i * anchor_mod

        tau_eff = self._effective_tau()
        logits = (q_t.unsqueeze(1) * summary).sum(dim=-1, dtype=torch.float32) / math.sqrt(rank) - (
            tau_eff * pricing_cost
        )
        gamma = nn_functional.softmax(logits, dim=1)
        routed = (gamma.to(x_step.dtype).unsqueeze(-1) * msg_i).sum(dim=1).unsqueeze(1)
        return self.w_o(self.post_norm(routed))


class ProductSphereSimplicialRouter(_ModuleBase):
    """Differentiable multi-head product-sphere Cayley simplicial router on (sqrt(m) S^{m-1})^H."""

    ROUTING_SOFTMAX_TEMP: float = 1.0

    def __init__(
        self,
        d_model: int,
        config: SphericalRouterConfig | None = None,
        rank: int | None = None,
        has_output_proj: bool = True,
        num_router_heads_override: int | None = None,
    ) -> None:
        """Initialize multi-head product-sphere Cayley rotations, STE routing, and RoPE cache.

        Args:
            d_model: Input hidden dimension.
            config: Optional router configuration; uses defaults if omitted.
            rank: Total output value dimension across all router heads (default ``d_model``).
            has_output_proj: Include output projection ``w_o`` when True.
            num_router_heads_override: Optional explicit head count overriding ``config``.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If dimensions or head divisibility invariants are invalid.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(d_model, "d_model", minimum=2)
        router_cfg = config if config is not None else SphericalRouterConfig()
        resolved_rank = d_model if rank is None else rank
        RangeValidator.require_positive_int(resolved_rank, "rank", minimum=2)
        resolved_heads = (
            num_router_heads_override
            if num_router_heads_override is not None
            else router_cfg.num_router_heads
        )
        RangeValidator.require_positive_int(resolved_heads, "num_router_heads", minimum=1)
        if resolved_rank % resolved_heads != 0:
            raise ValueError(
                f"rank ({resolved_rank}) must be divisible by num_router_heads ({resolved_heads})."
            )
        head_dim = resolved_rank // resolved_heads
        if head_dim % 2 != 0:
            raise ValueError(f"Per-router-head dim ({head_dim}) must be even for RoPE.")
        super().__init__()

        self.d_model = d_model
        self.rank = resolved_rank
        self.num_router_heads = resolved_heads
        self.head_dim = head_dim
        self.arity = router_cfg.arity
        self.place_dim = router_cfg.place_dim
        self.num_sweeps = router_cfg.num_sweeps
        self.causal_window = router_cfg.causal_window
        self.pricing_mode = router_cfg.pricing_mode
        self.is_zero_tau = router_cfg.is_zero_tau
        self.is_calibrated_pricing = router_cfg.is_calibrated_pricing
        self.is_differentiable_routing = router_cfg.is_differentiable_routing
        self.can_use_triton_kernel = router_cfg.can_use_triton_kernel
        self.has_output_proj = has_output_proj

        self.w_pos = nn.Linear(d_model, self.num_router_heads * self.place_dim, bias=False)
        self.w_u = nn.Linear(d_model, self.rank, bias=False)
        self.w_q = nn.Linear(d_model, self.rank, bias=False)
        self.w_o: nn.Linear | None = (
            nn.Linear(self.rank, d_model, bias=False) if has_output_proj else None
        )

        self.u_norm = PerHeadRMSNorm(self.num_router_heads, self.head_dim)
        self.post_norm = PerHeadRMSNorm(self.num_router_heads, self.head_dim)

        num_roles = self.arity - 1
        role_init = 1.0 / math.sqrt(max(num_roles, 1))
        self.role_gates = nn.Parameter(
            torch.full((self.num_router_heads, num_roles, self.head_dim), role_init)
        )
        self.cp_weights = nn.Parameter(torch.full((self.num_router_heads, self.head_dim), 0.5))
        self.self_gate = nn.Parameter(torch.full((self.num_router_heads, self.head_dim), 0.5))

        init_raw_tau = (
            -30.0
            if self.is_zero_tau
            else math.log(math.expm1(max(router_cfg.init_tau, 1e-4)))
        )
        self.raw_tau = nn.Parameter(
            torch.full((self.num_router_heads,), init_raw_tau, dtype=torch.float32),
            requires_grad=not self.is_zero_tau,
        )

        gen = torch.Generator().manual_seed(42)
        self.raw_metric_scales = nn.Parameter(
            torch.randn(self.num_router_heads, self.num_sweeps, self.place_dim, generator=gen)
            * 0.35
        )
        self.raw_role_skew = nn.Parameter(
            torch.randn(
                self.num_router_heads,
                num_roles,
                self.place_dim,
                self.place_dim,
                generator=gen,
            )
            * 0.15
        )

        base_lambdas = (2.4, 0.55, 0.12, 0.008)
        lam_vals = [
            base_lambdas[idx] if idx < len(base_lambdas) else 0.05
            for idx in range(self.num_sweeps)
        ]
        raw_lams = [math.log(math.expm1(max(val, 1e-4))) for val in lam_vals]
        lam_tensor = torch.tensor(raw_lams, dtype=torch.float32).unsqueeze(0).repeat(
            self.num_router_heads, 1
        )
        self.raw_time_lambdas = nn.Parameter(lam_tensor, requires_grad=False)

        self.pricing_scale: float = (
            RoleRotatedSimplicialRouter.pairwise_calibration_factor(self.arity)
            if (
                self.is_calibrated_pricing
                and self.pricing_mode == GeometricPricingMode.EXACT_MEAN_PAIRWISE
            )
            else 1.0
        )

        dirs = SphericalHullRouter.build_quadrature_directions(
            self.place_dim, router_cfg.num_width_dirs
        )
        self.register_buffer("unit_dirs", dirs)
        self.c_m = math.exp(
            math.lgamma(0.5 * self.place_dim)
            - 0.5 * math.log(math.pi)
            - math.lgamma(0.5 * (self.place_dim + 1.0))
        )

        w_eff_init = max(self.causal_window, num_roles * (2 ** max(self.num_sweeps - 1, 0)) + 1)
        max_lag_len = max(router_cfg.max_seq_len, w_eff_init)
        pos_cos, pos_sin = RoleRotatedSimplicialRouter.build_pos_rotary_tables(
            seq_len=max_lag_len,
            dim=self.head_dim,
            device=self.w_pos.weight.device,
        )
        self.register_buffer("pos_cos_cached", pos_cos, persistent=False)
        self.register_buffer("pos_sin_cached", pos_sin, persistent=False)

        pair_indices = torch.triu_indices(self.arity, self.arity, offset=1)
        self.register_buffer("pair_i", pair_indices[0], persistent=False)
        self.register_buffer("pair_j", pair_indices[1], persistent=False)

        self.is_recording_wire_telemetry = False
        self.last_wire_telemetry: WireTelemetry | None = None

    def cayley_role_rotations(self, device: torch.device) -> torch.Tensor:
        """Compute per-head SO(m) orthogonal role rotations of shape ``(H_r, k-1, m, m)``."""
        raw_skew = self.raw_role_skew.float()
        skew = 0.5 * (raw_skew - raw_skew.transpose(-1, -2))
        eye = torch.eye(self.place_dim, device=device, dtype=torch.float32).view(
            1, 1, self.place_dim, self.place_dim
        )
        return torch.linalg.solve(eye + skew, eye - skew)

    def spherical_coords(self, x: torch.Tensor) -> torch.Tensor:
        """Project states onto ``(sqrt(m) * S^{m-1})^{H_r}`` -> ``(B, H_r, N, m)``."""
        batch_size, seq_len, _ = x.shape
        raw = self.w_pos(x).float().view(batch_size, seq_len, self.num_router_heads, self.place_dim)
        normed = nn_functional.normalize(raw, p=2, dim=-1) * math.sqrt(self.place_dim)
        return normed.transpose(1, 2).contiguous()

    def normalized_mean_width(self, coords: torch.Tensor) -> torch.Tensor:
        """Estimate Sudakov-Fernique normalized convex-hull mean width W_bar(S)."""
        proj = torch.matmul(coords, self.unit_dirs.float())
        widths = proj.amax(dim=-2) - proj.amin(dim=-2)
        return widths.mean(dim=-1) / self.c_m

    def exact_mean_pairwise_distance(self, coords: torch.Tensor) -> torch.Tensor:
        """Compute NaN-safe mean pairwise Euclidean distance across simplex edges."""
        diff = coords[..., self.pair_i, :] - coords[..., self.pair_j, :]
        return diff.pow(2).sum(dim=-1).clamp_min(1e-12).sqrt().mean(dim=-1)

    def _effective_tau(self) -> torch.Tensor | float:
        """Return per-head effective pricing temperature ``(1, H_r, 1, 1)`` or ``0.0``."""
        if self.is_zero_tau:
            return 0.0
        tau = (
            nn_functional.softplus(self.raw_tau.float())
            * math.sqrt(4.0 / self.place_dim)
            * self.pricing_scale
        )
        return tau.view(1, self.num_router_heads, 1, 1)

    def _forward_chunked_differentiable(
        self,
        coords: torch.Tensor,
        rot_coords: torch.Tensor,
        u: torch.Tensor,
        q: torch.Tensor,
        u_pos: torch.Tensor,
        cos_pos: torch.Tensor,
        sin_pos: torch.Tensor,
        metric_scales: torch.Tensor,
        sqrt_scales: torch.Tensor,
        time_lambdas: torch.Tensor,
        w_past: int,
    ) -> torch.Tensor:
        """Execute O(N W) causal block-chunked differentiable STE simplicial routing."""
        batch_size, h_r, seq_len, d_h = u.shape
        m_dim = self.place_dim
        num_sweeps = self.num_sweeps
        arity = self.arity
        num_roles = arity - 1
        chunk_size = max(w_past, 1)
        tau_eff = self._effective_tau()
        anchor_mod = (
            1.0 + self.self_gate.to(u.dtype).view(1, h_r, 1, d_h) * u
        ).unsqueeze(2)

        routed_chunks: list[torch.Tensor] = []
        hull_acc = torch.zeros((), device=u.device, dtype=torch.float32)
        pair_acc = torch.zeros((), device=u.device, dtype=torch.float32)
        phys_acc = torch.zeros((), device=u.device, dtype=torch.float32)
        active_count = torch.zeros((), device=u.device, dtype=torch.float32)

        for q_start in range(0, seq_len, chunk_size):
            q_end = min(q_start + chunk_size, seq_len)
            l_len = q_end - q_start
            k_start = max(0, q_start - w_past)
            k_end = max(0, q_end - 1)
            k_len = k_end - k_start

            if k_len == 0:
                routed_chunks.append(u[:, :, q_start:q_end, :] * 0.0)
                continue

            q_pos = torch.arange(q_start, q_end, device=u.device).view(l_len, 1)
            k_pos = torch.arange(k_start, k_end, device=u.device).view(1, k_len)
            lags = q_pos - k_pos
            valid_mask = ((lags >= 1) & (lags <= w_past)).view(1, 1, 1, l_len, k_len)

            p_q = coords[:, :, q_start:q_end, :]
            k_slice = rot_coords[:, :, :, k_start:k_end, :]
            scaled_q = p_q.unsqueeze(2) * metric_scales.view(1, h_r, num_sweeps, 1, m_dim)
            q_norm = (scaled_q * p_q.unsqueeze(2)).sum(dim=-1).view(
                batch_size, h_r, num_sweeps, 1, l_len, 1
            )
            k_norm = torch.einsum("bhskm,ham->bhask", k_slice.pow(2), metric_scales).unsqueeze(-2)
            cross = torch.matmul(scaled_q.unsqueeze(3), k_slice.unsqueeze(2).transpose(-1, -2))
            dist_geo = (q_norm + k_norm - 2.0 * cross).clamp_min(0.0)
            log_lags = torch.log1p(lags.clamp_min(0).float()).view(1, 1, 1, 1, l_len, k_len)
            dist = dist_geo + time_lambdas.view(1, h_r, num_sweeps, 1, 1, 1) * log_lags

            u_pos_k = u_pos[:, :, k_start:k_end, :].unsqueeze(2)
            cos_neg_q = cos_pos[q_start:q_end].view(1, 1, 1, l_len, d_h)
            sin_neg_q = (-sin_pos[q_start:q_end]).view(1, 1, 1, l_len, d_h)
            c_self_chunk = p_q.unsqueeze(2).expand(batch_size, h_r, num_sweeps, l_len, m_dim)

            used_mask = torch.zeros(
                (batch_size, h_r, num_sweeps, l_len, k_len),
                dtype=torch.bool,
                device=u.device,
            )
            nbr_rot_roles: list[torch.Tensor] = []
            nbr_raw_roles: list[torch.Tensor] = []
            tilde_u_roles: list[torch.Tensor] = []
            valid_roles: list[torch.Tensor] = []
            raw_k = (
                coords[:, :, k_start:k_end, :].unsqueeze(2)
                if self.is_recording_wire_telemetry
                else None
            )

            for role_idx in range(num_roles):
                role_valid = valid_mask & (~used_mask)
                has_valid = role_valid.any(dim=-1, keepdim=True)
                dist_s = dist[:, :, :, role_idx, :, :]
                logits_s = (-dist_s / self.ROUTING_SOFTMAX_TEMP).masked_fill(
                    ~role_valid, float("-inf")
                )
                logits_s = torch.where(
                    has_valid,
                    logits_s,
                    torch.zeros((), device=u.device, dtype=dist_s.dtype),
                )
                w_soft = nn_functional.softmax(logits_s, dim=-1) * has_valid.to(dist_s.dtype)
                hard_idx = dist_s.masked_fill(~role_valid, float("inf")).argmin(
                    dim=-1, keepdim=True
                )
                w_hard = torch.zeros_like(w_soft).scatter_(-1, hard_idx, 1.0) * has_valid.to(
                    dist_s.dtype
                )
                used_mask = used_mask | (w_hard > 0.5)
                w_ste = w_hard - w_soft.detach() + w_soft

                nbr_rot_s = torch.matmul(w_ste, k_slice[:, :, role_idx, :, :].unsqueeze(2))
                nbr_rot_s = torch.where(has_valid, nbr_rot_s, c_self_chunk)
                nbr_rot_roles.append(nbr_rot_s)

                if raw_k is not None:
                    nbr_raw_s = torch.matmul(w_ste.detach(), raw_k)
                    nbr_raw_s = torch.where(has_valid, nbr_raw_s, c_self_chunk)
                    nbr_raw_roles.append(nbr_raw_s)

                nbr_u_pos_s = torch.matmul(w_ste.to(u.dtype), u_pos_k)
                tilde_u_s = RoPECausalAttention.apply_rotary_embedding(
                    nbr_u_pos_s, cos_neg_q, sin_neg_q
                )
                tilde_u_s = tilde_u_s.masked_fill(~has_valid, 0.0)
                tilde_u_roles.append(tilde_u_s)
                valid_roles.append(has_valid.squeeze(-1))

            nbr_coords_rot = torch.stack(nbr_rot_roles, dim=-2)
            tilde_u = torch.stack(tilde_u_roles, dim=-2)
            valid_nbr = torch.stack(valid_roles, dim=-1)

            simplex_role = torch.cat([c_self_chunk.unsqueeze(-2), nbr_coords_rot], dim=-2)
            scaled_simplex = simplex_role * sqrt_scales
            if self.pricing_mode == GeometricPricingMode.EXACT_MEAN_PAIRWISE:
                pricing_cost = self.exact_mean_pairwise_distance(scaled_simplex)
            else:
                pricing_cost = self.normalized_mean_width(scaled_simplex)

            all_valid = valid_nbr.all(dim=-1, keepdim=True).to(u.dtype)
            msg_c = SimplicialContractionDispatcher.contract(
                tilde_u=tilde_u,
                role_gates=self.role_gates.view(1, h_r, 1, 1, num_roles, d_h),
                cp_weights=self.cp_weights.view(1, h_r, 1, 1, d_h),
                all_valid=all_valid,
                can_use_triton_kernel=self.can_use_triton_kernel,
            )
            summary_c = msg_c * anchor_mod[:, :, :, q_start:q_end, :]
            q_chunk = q[:, :, q_start:q_end, :].unsqueeze(2)
            logits_c = (q_chunk * summary_c).sum(dim=-1, dtype=torch.float32) / math.sqrt(d_h) - (
                tau_eff * pricing_cost
            )
            gamma_c = nn_functional.softmax(logits_c, dim=2)
            routed_c = (gamma_c.to(u.dtype).unsqueeze(-1) * msg_c).sum(dim=2)
            routed_chunks.append(routed_c)

            if self.is_recording_wire_telemetry:
                with torch.no_grad():
                    active_mask = (
                        torch.arange(q_start, q_end, device=u.device) >= arity
                    ).float().view(1, 1, 1, l_len)
                    active_count = active_count + active_mask.expand(
                        batch_size, h_r, 1, l_len
                    ).sum()
                    mw_role = self.normalized_mean_width(simplex_role)
                    r_diff = simplex_role.unsqueeze(-2) - simplex_role.unsqueeze(-3)
                    pair_sum = 0.5 * torch.linalg.norm(r_diff, dim=-1).sum(dim=(-1, -2))
                    hull_acc = hull_acc + (
                        (gamma_c * mw_role).sum(dim=2, keepdim=True) * active_mask
                    ).sum()
                    pair_acc = pair_acc + (
                        (gamma_c * pair_sum).sum(dim=2, keepdim=True) * active_mask
                    ).sum()
                    nbr_coords_raw = torch.stack(nbr_raw_roles, dim=-2)
                    simplex_raw = torch.cat([c_self_chunk.unsqueeze(-2), nbr_coords_raw], dim=-2)
                    mw_phys = self.normalized_mean_width(simplex_raw)
                    phys_acc = phys_acc + (
                        (gamma_c * mw_phys).sum(dim=2, keepdim=True) * active_mask
                    ).sum()

        if self.is_recording_wire_telemetry:
            denom = active_count.clamp_min(1.0)
            hull_val = float((hull_acc / denom).item())
            pair_val = float((pair_acc / denom).item())
            phys_val = float((phys_acc / denom).item())
            self.last_wire_telemetry = WireTelemetry(
                hull_cost=hull_val,
                pairwise_cost=pair_val,
                wire_ratio=float(pair_val / max(hull_val, 1e-6)),
                physical_hull_cost=phys_val,
            )

        return torch.cat(routed_chunks, dim=2)

    def _forward_hard_gather(
        self,
        coords: torch.Tensor,
        role_rots: torch.Tensor,
        rot_coords: torch.Tensor,
        u: torch.Tensor,
        q: torch.Tensor,
        u_pos: torch.Tensor,
        cos_pos: torch.Tensor,
        sin_pos: torch.Tensor,
        metric_scales: torch.Tensor,
        sqrt_scales: torch.Tensor,
        time_lambdas: torch.Tensor,
        w_eff: int,
        w_past: int,
    ) -> torch.Tensor:
        """Execute zero-unfold direct gather multi-head product-sphere simplicial routing."""
        batch_size, h_r, seq_len, d_h = u.shape
        m_dim = self.place_dim
        num_sweeps = self.num_sweeps
        arity = self.arity
        num_roles = arity - 1

        time_pad = torch.arange(-w_past, seq_len, device=u.device)
        t_win = time_pad.unfold(0, w_eff, 1)
        past_valid = (t_win[:, :-1] >= 0).view(1, 1, 1, seq_len, w_past)

        with torch.no_grad():
            rot_pad = nn_functional.pad(rot_coords, (0, 0, w_past, 0), value=0.0)
            rot_past = rot_pad.unfold(3, w_eff, 1).transpose(-1, -2)[:, :, :, :, :-1, :]
            diff_sq = (coords.view(batch_size, h_r, 1, seq_len, 1, m_dim) - rot_past).pow(2)
            dist = torch.einsum("bhsnwm,ham->bhasnw", diff_sq, metric_scales)

            lags_vec = torch.arange(w_past, 0, -1, device=u.device, dtype=torch.float32)
            log_lags = torch.log1p(lags_vec).view(1, 1, 1, 1, 1, w_past)
            dist = dist + time_lambdas.view(1, h_r, num_sweeps, 1, 1, 1) * log_lags
            dist = dist.masked_fill(~past_valid.unsqueeze(3), float("inf"))

            chosen = []
            used_mask = torch.zeros(
                (batch_size, h_r, num_sweeps, seq_len, w_past),
                dtype=torch.bool,
                device=u.device,
            )
            for role_idx in range(num_roles):
                dist_role = dist[:, :, :, role_idx, :, :].masked_fill(used_mask, float("inf"))
                idx_role = dist_role.argmin(dim=-1, keepdim=True)
                chosen.append(idx_role)
                used_mask.scatter_(-1, idx_role, True)
            topk_idx = torch.cat(chosen, dim=-1)

        valid_nbr = torch.gather(
            past_valid.expand(batch_size, h_r, num_sweeps, seq_len, w_past),
            dim=-1,
            index=topk_idx,
        )
        flat_idx = topk_idx.permute(0, 1, 3, 2, 4).reshape(
            batch_size, h_r, seq_len, num_sweeps * num_roles
        )
        n_idx = torch.arange(seq_len, device=u.device).view(1, 1, seq_len, 1)
        seq_idx_flat = (n_idx + flat_idx - w_past).clamp(0, seq_len - 1).reshape(
            batch_size, h_r, seq_len * num_sweeps * num_roles
        )

        nbr_coords_raw = (
            torch.gather(
                coords,
                dim=2,
                index=seq_idx_flat.unsqueeze(-1).expand(
                    batch_size, h_r, seq_len * num_sweeps * num_roles, m_dim
                ),
            )
            .view(batch_size, h_r, seq_len, num_sweeps, num_roles, m_dim)
            .permute(0, 1, 3, 2, 4, 5)
        )
        nbr_coords_rot = torch.einsum("hsdm,bhansm->bhansd", role_rots, nbr_coords_raw)

        nbr_u_pos = (
            torch.gather(
                u_pos,
                dim=2,
                index=seq_idx_flat.unsqueeze(-1).expand(
                    batch_size, h_r, seq_len * num_sweeps * num_roles, d_h
                ),
            )
            .view(batch_size, h_r, seq_len, num_sweeps, num_roles, d_h)
            .permute(0, 1, 3, 2, 4, 5)
        )
        tilde_u = RoPECausalAttention.apply_rotary_embedding(
            nbr_u_pos,
            cos_pos.view(1, 1, 1, seq_len, 1, d_h),
            (-sin_pos).view(1, 1, 1, seq_len, 1, d_h),
        )
        tilde_u = tilde_u.masked_fill(~valid_nbr.unsqueeze(-1), 0.0)

        c_self_exp = coords.unsqueeze(2).unsqueeze(-2)
        nbr_coords_raw = torch.where(valid_nbr.unsqueeze(-1), nbr_coords_raw, c_self_exp)
        nbr_coords_rot = torch.where(valid_nbr.unsqueeze(-1), nbr_coords_rot, c_self_exp)

        simplex_raw = torch.cat(
            [c_self_exp.expand(batch_size, h_r, num_sweeps, seq_len, 1, m_dim), nbr_coords_raw],
            dim=-2,
        )
        simplex_role = torch.cat(
            [c_self_exp.expand(batch_size, h_r, num_sweeps, seq_len, 1, m_dim), nbr_coords_rot],
            dim=-2,
        )
        scaled_simplex = simplex_role * sqrt_scales
        if self.pricing_mode == GeometricPricingMode.EXACT_MEAN_PAIRWISE:
            pricing_cost = self.exact_mean_pairwise_distance(scaled_simplex)
        else:
            pricing_cost = self.normalized_mean_width(scaled_simplex)

        all_valid = valid_nbr.all(dim=-1, keepdim=True).to(u.dtype)
        msg_i = SimplicialContractionDispatcher.contract(
            tilde_u=tilde_u,
            role_gates=self.role_gates.view(1, h_r, 1, 1, num_roles, d_h),
            cp_weights=self.cp_weights.view(1, h_r, 1, 1, d_h),
            all_valid=all_valid,
            can_use_triton_kernel=self.can_use_triton_kernel,
        )
        anchor_mod = (1.0 + self.self_gate.to(u.dtype).view(1, h_r, 1, d_h) * u).unsqueeze(2)
        summary = msg_i * anchor_mod
        tau_eff = self._effective_tau()
        logits = (q.unsqueeze(2) * summary).sum(dim=-1, dtype=torch.float32) / math.sqrt(d_h) - (
            tau_eff * pricing_cost
        )
        gamma = nn_functional.softmax(logits, dim=2)

        if self.is_recording_wire_telemetry:
            with torch.no_grad():
                active_mask = (torch.arange(seq_len, device=u.device) >= arity).float().view(
                    1, 1, 1, seq_len
                )
                denom = active_mask.expand(batch_size, h_r, 1, seq_len).sum().clamp_min(1.0)
                mw_phys = self.normalized_mean_width(simplex_raw)
                mw_role = self.normalized_mean_width(simplex_role)
                r_diff = simplex_role.unsqueeze(-2) - simplex_role.unsqueeze(-3)
                pair_sum = 0.5 * torch.linalg.norm(r_diff, dim=-1).sum(dim=(-1, -2))
                hull_c = (
                    (gamma * mw_role).sum(dim=2, keepdim=True) * active_mask
                ).sum() / denom
                pair_c = (
                    (gamma * pair_sum).sum(dim=2, keepdim=True) * active_mask
                ).sum() / denom
                phys_c = (
                    (gamma * mw_phys).sum(dim=2, keepdim=True) * active_mask
                ).sum() / denom
                self.last_wire_telemetry = WireTelemetry(
                    hull_cost=float(hull_c.item()),
                    pairwise_cost=float(pair_c.item()),
                    wire_ratio=float((pair_c / hull_c.clamp_min(1e-6)).item()),
                    physical_hull_cost=float(phys_c.item()),
                )

        return (gamma.to(u.dtype).unsqueeze(-1) * msg_i).sum(dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute multi-head product-sphere Cayley simplicial routing.

        Args:
            x: Input tensor of shape ``(batch, seq_len, d_model)``.

        Returns:
            Routed output tensor of shape ``(batch, seq_len, d_model)`` when
            ``has_output_proj`` is True, otherwise ``(batch, seq_len, rank)``.
        """
        batch_size, seq_len, _ = x.shape
        h_r, d_h, m_dim = self.num_router_heads, self.head_dim, self.place_dim
        arity, num_sweeps = self.arity, self.num_sweeps
        num_roles = arity - 1
        w_eff = max(self.causal_window, num_roles * (2 ** max(num_sweeps - 1, 0)) + 1)
        w_past = w_eff - 1

        coords = self.spherical_coords(x)
        role_rots = self.cayley_role_rotations(x.device)
        rot_coords = torch.einsum("hsdm,bhnm->bhsnd", role_rots, coords)

        u = self.u_norm(self.w_u(x).view(batch_size, seq_len, h_r, d_h).transpose(1, 2))
        q = self.w_q(x).view(batch_size, seq_len, h_r, d_h).transpose(1, 2)
        self.pos_cos_cached, self.pos_sin_cached = (
            RoleRotatedSimplicialRouter.ensure_pos_rotary_tables(
                cos_cached=self.pos_cos_cached,
                sin_cached=self.pos_sin_cached,
                seq_len=seq_len,
                dim=d_h,
                device=x.device,
            )
        )
        cos_pos = self.pos_cos_cached[:seq_len].to(u.dtype)
        sin_pos = self.pos_sin_cached[:seq_len].to(u.dtype)
        u_pos = RoPECausalAttention.apply_rotary_embedding(
            u, cos_pos.view(1, 1, seq_len, d_h), sin_pos.view(1, 1, seq_len, d_h)
        )

        metric_scales = nn_functional.softplus(self.raw_metric_scales.float())
        sqrt_scales = metric_scales.sqrt().view(1, h_r, num_sweeps, 1, 1, m_dim)
        time_lambdas = nn_functional.softplus(self.raw_time_lambdas.float())

        if self.is_differentiable_routing:
            routed = self._forward_chunked_differentiable(
                coords=coords,
                rot_coords=rot_coords,
                u=u,
                q=q,
                u_pos=u_pos,
                cos_pos=cos_pos,
                sin_pos=sin_pos,
                metric_scales=metric_scales,
                sqrt_scales=sqrt_scales,
                time_lambdas=time_lambdas,
                w_past=w_past,
            )
        else:
            routed = self._forward_hard_gather(
                coords=coords,
                role_rots=role_rots,
                rot_coords=rot_coords,
                u=u,
                q=q,
                u_pos=u_pos,
                cos_pos=cos_pos,
                sin_pos=sin_pos,
                metric_scales=metric_scales,
                sqrt_scales=sqrt_scales,
                time_lambdas=time_lambdas,
                w_eff=w_eff,
                w_past=w_past,
            )

        out = (
            self.post_norm(routed)
            .transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.rank)
        )
        if self.w_o is not None:
            return self.w_o(out)
        return out

    def forward_step_with_state(
        self,
        x_step: torch.Tensor,
        state: _LayerDecodeState,
        pos_t: int,
    ) -> torch.Tensor:
        """Decode one token step for product-sphere heads using an explicit layer state.

        Args:
            x_step: Single-token hidden state of shape ``(batch, 1, d_model)``.
            state: Mutable per-layer decode buffer state owning ``u_ring`` and ``p_ring``.
            pos_t: Zero-based sequence step index for the incoming token.

        Returns:
            Routed output tensor of shape ``(batch, 1, d_model)`` when
            ``has_output_proj`` is True, otherwise ``(batch, 1, rank)``.

        Raises:
            ValueError: If ``x_step`` does not have sequence length 1.
        """
        if x_step.ndim != 3 or x_step.size(1) != 1:
            raise ValueError(f"forward_step expects (batch, 1, d_model), got {x_step.shape}.")
        batch_size = x_step.size(0)
        h_r, d_h, m_dim = self.num_router_heads, self.head_dim, self.place_dim
        arity, num_sweeps = self.arity, self.num_sweeps
        num_roles = arity - 1
        w_eff = max(self.causal_window, num_roles * (2 ** max(num_sweeps - 1, 0)) + 1)
        w_past = w_eff - 1

        if state.u_ring is None or state.p_ring is None:
            state.ring_capacity = w_past
            state.u_ring = torch.zeros(
                (batch_size, h_r, w_past, d_h),
                device=x_step.device,
                dtype=x_step.dtype,
            )
            state.p_ring = torch.zeros(
                (batch_size, h_r, w_past, m_dim),
                device=x_step.device,
                dtype=x_step.dtype,
            )

        coords_t = self.spherical_coords(x_step).squeeze(2)
        role_rots = self.cayley_role_rotations(x_step.device)
        u_t = self.u_norm(self.w_u(x_step).view(batch_size, 1, h_r, d_h).transpose(1, 2)).squeeze(
            2
        )
        q_t = self.w_q(x_step).view(batch_size, 1, h_r, d_h).transpose(1, 2).squeeze(2)

        self.pos_cos_cached, self.pos_sin_cached = (
            RoleRotatedSimplicialRouter.ensure_pos_rotary_tables(
                cos_cached=self.pos_cos_cached,
                sin_cached=self.pos_sin_cached,
                seq_len=pos_t + 1,
                dim=d_h,
                device=x_step.device,
            )
        )
        cos_t = self.pos_cos_cached[pos_t : pos_t + 1].to(u_t.dtype).view(1, 1, d_h)
        sin_t = self.pos_sin_cached[pos_t : pos_t + 1].to(u_t.dtype).view(1, 1, d_h)
        u_pos_t = RoPECausalAttention.apply_rotary_embedding(u_t, cos_t, sin_t)

        metric_scales = nn_functional.softplus(self.raw_metric_scales.float())
        sqrt_scales = metric_scales.sqrt().view(1, h_r, num_sweeps, 1, m_dim)
        time_lambdas = nn_functional.softplus(self.raw_time_lambdas.float()).view(
            1, h_r, num_sweeps, 1, 1
        )

        n_past = min(pos_t, w_past)
        if n_past == 0:
            nbr_coords_rot = coords_t.view(batch_size, h_r, 1, 1, m_dim).expand(
                batch_size, h_r, num_sweeps, num_roles, m_dim
            )
            tilde_u = torch.zeros(
                (batch_size, h_r, num_sweeps, num_roles, d_h),
                device=x_step.device,
                dtype=x_step.dtype,
            )
            valid_nbr = torch.zeros(
                (batch_size, h_r, num_sweeps, num_roles),
                device=x_step.device,
                dtype=torch.bool,
            )
        else:
            slot = pos_t % w_past
            if pos_t < w_past:
                p_hist = state.p_ring[:, :, :n_past, :].float()
                ring_offset = 0
            elif slot == 0:
                p_hist = state.p_ring.float()
                ring_offset = 0
            else:
                p_hist = torch.cat(
                    [state.p_ring[:, :, slot:, :], state.p_ring[:, :, :slot, :]], dim=2
                ).float()
                ring_offset = slot

            with torch.no_grad():
                rot_hist = torch.einsum("hsdm,bhwm->bhswd", role_rots, p_hist)
                diff_sq = (coords_t.view(batch_size, h_r, 1, 1, m_dim) - rot_hist).pow(2)
                dist = torch.einsum("bhswm,ham->bhasw", diff_sq, metric_scales)
                lags_vec = torch.arange(n_past, 0, -1, device=x_step.device, dtype=torch.float32)
                dist = dist + time_lambdas * torch.log1p(lags_vec).view(1, 1, 1, 1, n_past)

                chosen = []
                valid_roles = []
                used_mask = torch.zeros(
                    (batch_size, h_r, num_sweeps, n_past),
                    dtype=torch.bool,
                    device=x_step.device,
                )
                for role_idx in range(num_roles):
                    avail = ~used_mask
                    has_avail = avail.any(dim=-1, keepdim=True)
                    dist_role = dist[:, :, :, role_idx, :].masked_fill(used_mask, float("inf"))
                    idx_role = dist_role.argmin(dim=-1, keepdim=True)
                    chosen.append(idx_role)
                    valid_roles.append(has_avail)
                    used_mask = used_mask | (
                        torch.zeros_like(used_mask).scatter_(-1, idx_role, True) & has_avail
                    )
                topk_idx = torch.cat(chosen, dim=-1)
                valid_nbr = torch.cat(valid_roles, dim=-1)

            ring_slots = (topk_idx + ring_offset) % w_past if pos_t >= w_past else topk_idx
            flat_slots = ring_slots.reshape(batch_size, h_r, num_sweeps * num_roles)
            nbr_coords_raw = torch.gather(
                p_hist.unsqueeze(2).expand(batch_size, h_r, num_sweeps, n_past, m_dim),
                dim=3,
                index=topk_idx.unsqueeze(-1).expand(batch_size, h_r, num_sweeps, num_roles, m_dim),
            )
            nbr_coords_rot = torch.einsum("hsdm,bhasm->bhasd", role_rots, nbr_coords_raw)
            nbr_u_pos = torch.gather(
                state.u_ring,
                dim=2,
                index=flat_slots.unsqueeze(-1).expand(batch_size, h_r, num_sweeps * num_roles, d_h),
            ).view(batch_size, h_r, num_sweeps, num_roles, d_h)
            tilde_u = RoPECausalAttention.apply_rotary_embedding(
                nbr_u_pos,
                cos_t.view(1, 1, 1, 1, d_h),
                (-sin_t).view(1, 1, 1, 1, d_h),
            )
            tilde_u = tilde_u.masked_fill(~valid_nbr.unsqueeze(-1), 0.0)
            c_self_exp = coords_t.view(batch_size, h_r, 1, 1, m_dim)
            nbr_coords_rot = torch.where(valid_nbr.unsqueeze(-1), nbr_coords_rot, c_self_exp)

        write_slot = pos_t % w_past
        state.u_ring[:, :, write_slot, :] = u_pos_t
        state.p_ring[:, :, write_slot, :] = coords_t.to(x_step.dtype)

        c_self_exp = coords_t.view(batch_size, h_r, 1, 1, m_dim).expand(
            batch_size, h_r, num_sweeps, 1, m_dim
        )
        simplex_role = torch.cat([c_self_exp, nbr_coords_rot], dim=-2)
        scaled_simplex = simplex_role * sqrt_scales
        if self.pricing_mode == GeometricPricingMode.EXACT_MEAN_PAIRWISE:
            pricing_cost = self.exact_mean_pairwise_distance(scaled_simplex)
        else:
            pricing_cost = self.normalized_mean_width(scaled_simplex)

        all_valid = valid_nbr.all(dim=-1, keepdim=True).to(x_step.dtype)
        msg_i = SimplicialContractionDispatcher.contract(
            tilde_u=tilde_u,
            role_gates=self.role_gates.view(1, h_r, 1, num_roles, d_h),
            cp_weights=self.cp_weights.view(1, h_r, 1, d_h),
            all_valid=all_valid,
            can_use_triton_kernel=self.can_use_triton_kernel,
        )
        anchor_mod = (1.0 + self.self_gate.to(x_step.dtype).view(1, h_r, d_h) * u_t).unsqueeze(2)
        summary = msg_i * anchor_mod
        tau_eff = self._effective_tau().squeeze(-1) if not self.is_zero_tau else 0.0
        logits = (q_t.unsqueeze(2) * summary).sum(dim=-1, dtype=torch.float32) / math.sqrt(d_h) - (
            tau_eff * pricing_cost
        )
        gamma = nn_functional.softmax(logits, dim=2)
        routed = (gamma.to(x_step.dtype).unsqueeze(-1) * msg_i).sum(dim=2).unsqueeze(2)
        out = self.post_norm(routed).transpose(1, 2).contiguous().view(batch_size, 1, self.rank)
        if self.w_o is not None:
            return self.w_o(out)
        return out

    def forward_step(
        self,
        x_step: torch.Tensor,
        cache: AutoregressiveDecodeCache,
        layer_idx: int,
    ) -> torch.Tensor:
        """Decode one token step using a fixed-size per-head ``(u_ring, p_ring)`` ring buffer."""
        state = cache.layer_state(layer_idx)
        pos_t = state.step
        out = self.forward_step_with_state(x_step=x_step, state=state, pos_t=pos_t)
        state.step = pos_t + 1
        return out


class IntraLayerHeadSplitAttention(_ModuleBase):
    """Intra-layer split mixing global RoPE attention heads with product-sphere simplicial."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        router_config: SphericalRouterConfig | None = None,
        max_seq_len: int = 4096,
    ) -> None:
        """Initialize intra-layer split mixer concatenating RoPE and product-sphere heads.

        Splits ``n_heads`` into ``h_attn = n_heads // 2`` global RoPE attention heads and
        ``h_router = n_heads - h_attn`` differentiable product-sphere simplicial heads
        before a shared output projection ``w_o``.

        Args:
            d_model: Hidden dimension divisible by ``n_heads``.
            n_heads: Total heads across RoPE and product-sphere branches (must be >= 2).
            router_config: Optional router configuration; uses defaults if omitted.
            max_seq_len: Maximum precomputed rotary sequence cache length.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
            ValueError: If head dimensions are invalid.
        """
        NeuralDependencyGuard.require_torch()
        RangeValidator.require_positive_int(d_model, "d_model", minimum=2)
        RangeValidator.require_positive_int(n_heads, "n_heads", minimum=2)
        RangeValidator.require_positive_int(max_seq_len, "max_seq_len", minimum=1)
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE.")
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.h_attn = n_heads // 2
        self.h_router = n_heads - self.h_attn
        self.d_attn = self.h_attn * head_dim
        self.d_router = self.h_router * head_dim

        self.qkv = nn.Linear(d_model, 3 * self.d_attn, bias=False)
        self.router_branch = ProductSphereSimplicialRouter(
            d_model=d_model,
            config=router_config,
            rank=self.d_router,
            has_output_proj=False,
            num_router_heads_override=self.h_router,
        )
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        cos_table, sin_table = RoPECausalAttention._build_rotary_tables(
            seq_len=max_seq_len,
            head_dim=self.head_dim,
            device=self.qkv.weight.device,
        )
        self.register_buffer("cos_cached", cos_table, persistent=False)
        self.register_buffer("sin_cached", sin_table, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute global RoPE heads and product-sphere simplicial heads concatenated to ``w_o``."""
        batch_size, seq_len, _ = x.shape
        self.cos_cached, self.sin_cached = RoPECausalAttention.ensure_rotary_cache(
            cos_cached=self.cos_cached,
            sin_cached=self.sin_cached,
            seq_len=seq_len,
            head_dim=self.head_dim,
            device=x.device,
        )
        q, k, v = RoPECausalAttention.project_rotary_qkv(
            qkv_layer=self.qkv,
            n_heads=self.h_attn,
            head_dim=self.head_dim,
            cos_cached=self.cos_cached,
            sin_cached=self.sin_cached,
            x=x,
        )
        y_attn = (
            RoPECausalAttention.scaled_dot_product_attention(q, k, v, is_causal=True)
            .transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.d_attn)
        )
        y_router = self.router_branch(x)
        return self.w_o(torch.cat([y_attn, y_router], dim=-1))

    def forward_step(
        self,
        x_step: torch.Tensor,
        cache: AutoregressiveDecodeCache,
        layer_idx: int,
    ) -> torch.Tensor:
        """Decode one token step updating RoPE KV-cache and product-sphere ring buffers."""
        if x_step.ndim != 3 or x_step.size(1) != 1:
            raise ValueError(f"forward_step expects (batch, 1, d_model), got {x_step.shape}.")
        batch_size = x_step.size(0)
        state = cache.layer_state(layer_idx)
        pos_t = state.step
        self.cos_cached, self.sin_cached = RoPECausalAttention.ensure_rotary_cache(
            cos_cached=self.cos_cached,
            sin_cached=self.sin_cached,
            seq_len=pos_t + 1,
            head_dim=self.head_dim,
            device=x_step.device,
        )
        q, k, v = self.qkv(x_step).chunk(3, dim=-1)
        q = q.view(batch_size, 1, self.h_attn, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, 1, self.h_attn, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, 1, self.h_attn, self.head_dim).transpose(1, 2)
        cos = self.cos_cached[:, :, pos_t : pos_t + 1, :].to(q.dtype)
        sin = self.sin_cached[:, :, pos_t : pos_t + 1, :].to(q.dtype)
        q = RoPECausalAttention.apply_rotary_embedding(q, cos, sin)
        k = RoPECausalAttention.apply_rotary_embedding(k, cos, sin)

        if state.k_cache is None or state.v_cache is None:
            state.k_cache = k
            state.v_cache = v
        else:
            state.k_cache = torch.cat([state.k_cache, k], dim=2)
            state.v_cache = torch.cat([state.v_cache, v], dim=2)

        y_attn = (
            RoPECausalAttention.scaled_dot_product_attention(
                q, state.k_cache, state.v_cache, is_causal=False
            )
            .transpose(1, 2)
            .contiguous()
            .view(batch_size, 1, self.d_attn)
        )
        y_router = self.router_branch.forward_step_with_state(
            x_step=x_step, state=state, pos_t=pos_t
        )
        state.step = pos_t + 1
        return self.w_o(torch.cat([y_attn, y_router], dim=-1))


class SimplicialTransformerBlock(_ModuleBase):
    """Pre-norm residual Transformer block pairing any mixer with SwiGLU MLP."""

    def __init__(
        self,
        mixer: _ModuleBase,
        d_model: int,
        mlp_hidden: int,
    ) -> None:
        """Initialize pre-norm residual Transformer block.

        Args:
            mixer: Token-mixing module (RoPE attention or spherical/simplicial router).
            d_model: Model hidden dimension.
            mlp_hidden: SwiGLU intermediate dimension.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
        """
        NeuralDependencyGuard.require_torch()
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = mixer
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUFeedForward(d_model, mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual mixer and SwiGLU feed-forward sublayers.

        Args:
            x: Input hidden states of shape ``(batch, seq_len, d_model)``.

        Returns:
            Updated hidden states of identical shape.
        """
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_step(
        self,
        x_step: torch.Tensor,
        cache: AutoregressiveDecodeCache,
        layer_idx: int,
    ) -> torch.Tensor:
        """Apply one incremental decoding step for residual mixer and SwiGLU MLP.

        Args:
            x_step: Single-token hidden states of shape ``(batch, 1, d_model)``.
            cache: Mutable autoregressive decoding cache.
            layer_idx: Zero-based transformer block index.

        Returns:
            Updated single-token hidden states of shape ``(batch, 1, d_model)``.
        """
        x_step = x_step + self.mixer.forward_step(self.norm1(x_step), cache, layer_idx)
        x_step = x_step + self.mlp(self.norm2(x_step))
        return x_step


class SimplicialLanguageModel(_ModuleBase):
    """Unified iso-parameter Transformer across pairwise, window, spherical, and simplicial."""

    def __init__(self, config: ModelConfig) -> None:
        """Construct an iso-parameter Transformer language or classifier model.

        Args:
            config: Validated ModelConfig specifying architecture and dimensions.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
        """
        NeuralDependencyGuard.require_torch()
        super().__init__()
        self.config = config
        self.architecture = config.architecture
        mlp_hidden = ArchitectureCostAnalyzer.matched_mlp_hidden(config)
        self.mlp_hidden = mlp_hidden
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)

        is_diff = (
            config.router.is_differentiable_routing
            or config.architecture.uses_differentiable_routing()
        )
        router_cfg = SphericalRouterConfig(
            arity=config.router.arity,
            place_dim=config.router.place_dim,
            num_sweeps=config.router.num_sweeps,
            causal_window=config.router.causal_window,
            num_width_dirs=config.router.num_width_dirs,
            init_tau=config.router.init_tau,
            pricing_mode=config.router.pricing_mode,
            is_fixed_dilated=config.architecture.uses_fixed_dilated_window(),
            is_zero_tau=(
                config.architecture.uses_zero_tau_control() or config.router.is_zero_tau
            ),
            is_naive_unfold=config.router.is_naive_unfold,
            max_seq_len=max(config.router.max_seq_len, config.max_seq_len),
            is_calibrated_pricing=config.router.is_calibrated_pricing,
            num_router_heads=config.effective_router_heads(),
            is_differentiable_routing=is_diff,
            can_use_triton_kernel=config.router.can_use_triton_kernel,
        )

        blocks = []
        for layer_idx in range(config.n_layers):
            if config.is_headsplit_layer(layer_idx):
                mixer: _ModuleBase = IntraLayerHeadSplitAttention(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    router_config=router_cfg,
                    max_seq_len=max(config.router.max_seq_len, config.max_seq_len),
                )
            elif config.is_sliding_window_layer(layer_idx):
                mixer = SlidingWindowRoPECausalAttention(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    window_size=config.router.causal_window,
                    max_seq_len=config.max_seq_len,
                )
            elif config.is_higher_order_layer(layer_idx):
                if config.architecture.uses_product_sphere_routing():
                    mixer = ProductSphereSimplicialRouter(
                        d_model=config.d_model,
                        config=router_cfg,
                    )
                elif config.architecture.uses_simplicial_spacetime():
                    mixer = RoleRotatedSimplicialRouter(
                        d_model=config.d_model,
                        config=router_cfg,
                    )
                else:
                    mixer = SphericalHullRouter(
                        d_model=config.d_model,
                        config=router_cfg,
                    )
            else:
                mixer = RoPECausalAttention(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    max_seq_len=config.max_seq_len,
                )
            blocks.append(SimplicialTransformerBlock(mixer, config.d_model, mlp_hidden))

        self.blocks = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(config.d_model)
        out_dim = config.out_classes if config.out_classes is not None else config.vocab_size
        self.head = nn.Linear(config.d_model, out_dim, bias=False)
        if config.out_classes is None:
            self.head.weight = self.tok_emb.weight

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=1.0 / math.sqrt(config.d_model))
        if config.out_classes is not None:
            nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / math.sqrt(config.d_model))

        depth_scale = 1.0 / math.sqrt(2.0 * config.n_layers)
        for block in self.blocks:
            if hasattr(block.mixer, "w_o") and block.mixer.w_o is not None:
                block.mixer.w_o.weight.data.mul_(depth_scale)
            block.mlp.w_down.weight.data.mul_(depth_scale)

    def non_embedding_params(self) -> int:
        """Count non-embedding, non-head parameters (including frozen geometric buffers).

        Returns:
            Total parameter elements excluding token embeddings and output head.
        """
        emb_ids = {id(self.tok_emb.weight), id(self.head.weight)}
        return sum(param.numel() for param in self.parameters() if id(param) not in emb_ids)

    def trainable_non_embedding_params(self) -> int:
        """Count exact gradient-receiving non-embedding, non-head parameters.

        Returns:
            Total ``requires_grad=True`` parameters excluding embeddings and output head.
        """
        emb_ids = {id(self.tok_emb.weight), id(self.head.weight)}
        return sum(
            param.numel()
            for param in self.parameters()
            if param.requires_grad and id(param) not in emb_ids
        )

    def optimizer_parameter_groups(self, weight_decay: float = 0.1) -> list[dict[str, object]]:
        """Partition trainable parameters into weight-decayed matrices and non-decayed vectors.

        Args:
            weight_decay: Non-negative L2 weight decay applied to 2D+ parameter tensors.

        Returns:
            Two-element optimizer parameter group list compatible with ``torch.optim.AdamW``.

        Raises:
            ValueError: If ``weight_decay`` is negative or non-finite.
        """
        RangeValidator.require_finite_float(weight_decay, "weight_decay", minimum=0.0)
        decay_params: list[torch.Tensor] = []
        no_decay_params: list[torch.Tensor] = []
        seen: set[int] = set()
        for param in self.parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)
        return [
            {"params": decay_params, "weight_decay": float(weight_decay)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def total_params(self) -> int:
        """Count unique total parameters accounting for weight tying.

        Returns:
            Total unique parameter elements in the model.
        """
        seen: set[int] = set()
        total = 0
        for param in self.parameters():
            param_id = id(param)
            if param_id not in seen:
                seen.add(param_id)
                total += param.numel()
        return total

    def init_decode_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> AutoregressiveDecodeCache:
        """Allocate per-layer KV-caches and fixed-size higher-order ring buffers.

        Args:
            batch_size: Number of parallel sequences.
            max_seq_len: Rotary/context length hint for the decoding session.
            device: Target PyTorch device for cache tensors.
            dtype: Tensor storage dtype (e.g., ``torch.bfloat16`` or ``torch.float32``).

        Returns:
            Initialized AutoregressiveDecodeCache matching all model blocks.
        """
        RangeValidator.require_positive_int(batch_size, "batch_size", minimum=1)
        RangeValidator.require_positive_int(max_seq_len, "max_seq_len", minimum=1)
        cfg = self.config
        head_dim = cfg.d_model // cfg.n_heads
        num_roles = cfg.router.arity - 1
        w_eff = max(
            cfg.router.causal_window,
            num_roles * (2 ** max(cfg.router.num_sweeps - 1, 0)) + 1,
        )
        w_past = w_eff - 1
        states: list[_LayerDecodeState] = []
        for layer_idx in range(cfg.n_layers):
            if cfg.is_headsplit_layer(layer_idx):
                h_attn = cfg.n_heads // 2
                h_r = cfg.n_heads - h_attn
                states.append(
                    _LayerDecodeState(
                        layer_kind="headsplit",
                        k_cache=torch.empty(
                            (batch_size, h_attn, 0, head_dim), device=device, dtype=dtype
                        ),
                        v_cache=torch.empty(
                            (batch_size, h_attn, 0, head_dim), device=device, dtype=dtype
                        ),
                        u_ring=torch.zeros(
                            (batch_size, h_r, w_past, head_dim), device=device, dtype=dtype
                        ),
                        p_ring=torch.zeros(
                            (batch_size, h_r, w_past, cfg.router.place_dim),
                            device=device,
                            dtype=dtype,
                        ),
                        ring_capacity=w_past,
                    )
                )
            elif cfg.is_sliding_window_layer(layer_idx):
                win = cfg.router.causal_window
                states.append(
                    _LayerDecodeState(
                        layer_kind="sliding_rope",
                        k_cache=torch.zeros(
                            (batch_size, cfg.n_heads, win, head_dim), device=device, dtype=dtype
                        ),
                        v_cache=torch.zeros(
                            (batch_size, cfg.n_heads, win, head_dim), device=device, dtype=dtype
                        ),
                        ring_capacity=win,
                    )
                )
            elif cfg.is_higher_order_layer(layer_idx):
                h_r = cfg.effective_router_heads()
                if cfg.architecture.uses_product_sphere_routing():
                    r_head_dim = cfg.d_model // h_r
                    u_ring = torch.zeros(
                        (batch_size, h_r, w_past, r_head_dim), device=device, dtype=dtype
                    )
                    p_ring = torch.zeros(
                        (batch_size, h_r, w_past, cfg.router.place_dim),
                        device=device,
                        dtype=dtype,
                    )
                else:
                    u_ring = torch.zeros(
                        (batch_size, w_past, cfg.d_model), device=device, dtype=dtype
                    )
                    p_ring = torch.zeros(
                        (batch_size, w_past, cfg.router.place_dim), device=device, dtype=dtype
                    )
                states.append(
                    _LayerDecodeState(
                        layer_kind="higher_order",
                        u_ring=u_ring,
                        p_ring=p_ring,
                        ring_capacity=w_past,
                    )
                )
            else:
                states.append(
                    _LayerDecodeState(
                        layer_kind="global_rope",
                        k_cache=torch.empty(
                            (batch_size, cfg.n_heads, 0, head_dim), device=device, dtype=dtype
                        ),
                        v_cache=torch.empty(
                            (batch_size, cfg.n_heads, 0, head_dim), device=device, dtype=dtype
                        ),
                    )
                )
        return AutoregressiveDecodeCache(
            batch_size=batch_size, max_seq_len=max_seq_len, layer_states=states
        )

    def decode_step(
        self,
        token_ids: torch.Tensor,
        cache: AutoregressiveDecodeCache,
    ) -> torch.Tensor:
        """Compute autoregressive logits incrementally using ``cache``.

        Supports single-token step ``(batch, 1)`` or sequential multi-token prefill
        ``(batch, seq_len)``.

        Args:
            token_ids: Integer token indices of shape ``(batch, step_len)``.
            cache: Mutable autoregressive decoding cache initialized via ``init_decode_cache``.

        Returns:
            Unnormalized logits of shape ``(batch, step_len, vocab_or_classes)``.

        Raises:
            ValueError: If ``token_ids`` does not have rank 2 or non-empty sequence axis.
        """
        if token_ids.ndim != 2 or token_ids.size(1) < 1:
            raise ValueError(f"decode_step expects (batch, step_len >= 1), got {token_ids.shape}.")
        step_len = token_ids.size(1)
        if step_len == 1:
            x_step = self.tok_emb(token_ids)
            for layer_idx, block in enumerate(self.blocks):
                x_step = block.forward_step(x_step, cache, layer_idx)
            return self.head(self.final_norm(x_step))

        outputs: list[torch.Tensor] = []
        for t_idx in range(step_len):
            tok_t = token_ids[:, t_idx : t_idx + 1]
            x_t = self.tok_emb(tok_t)
            for layer_idx, block in enumerate(self.blocks):
                x_t = block.forward_step(x_t, cache, layer_idx)
            outputs.append(self.head(self.final_norm(x_t)))
        return torch.cat(outputs, dim=1)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute autoregressive logits for input token index sequences.

        Args:
            token_ids: Integer token indices of shape ``(batch, seq_len)``.

        Returns:
            Unnormalized logits of shape ``(batch, seq_len, vocab_or_classes)``.
        """
        x = self.tok_emb(token_ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.final_norm(x))


class IsoParameterModelFactory:
    """Factory constructing iso-parameter models matched to the RoPE baseline."""

    @classmethod
    def build(
        cls,
        architecture: RoutingArchitecture | str = RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
        vocab_size: int = 50304,
        d_model: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        arity: int = 4,
        place_dim: int = 4,
        num_sweeps: int = 4,
        causal_window: int = 128,
        init_tau: float = 0.15,
        pricing_mode: GeometricPricingMode | str = GeometricPricingMode.CONVEX_HULL_WIDTH,
        max_seq_len: int = 4096,
        out_classes: int | None = None,
        is_calibrated_pricing: bool = False,
        num_router_heads: int = 1,
        is_differentiable_routing: bool = False,
        can_use_triton_kernel: bool = True,
    ) -> SimplicialLanguageModel:
        """Instantiate an iso-parameter SimplicialLanguageModel for the given architecture.

        Args:
            architecture: Target RoutingArchitecture variant or canonical string.
            vocab_size: Vocabulary size for token embedding table.
            d_model: Model hidden width.
            n_layers: Number of transformer blocks.
            n_heads: Number of attention heads in pairwise RoPE blocks.
            arity: Contraction arity k in higher-order blocks.
            place_dim: Spherical placement dimension m.
            num_sweeps: Number of causal routing sweeps A.
            causal_window: Causal lookback window W.
            init_tau: Initial convex-hull width penalty temperature tau.
            pricing_mode: Geometric pricing regularization mode (hull or pairwise).
            max_seq_len: Maximum supported rotary position cache length.
            out_classes: Optional classification head size; None ties head to embeddings.
            is_calibrated_pricing: Scale pairwise penalty to match convex-hull width.
            num_router_heads: Product-sphere router head count (1 defaults to ``n_heads``).
            is_differentiable_routing: Enable Straight-Through differentiable routing.
            can_use_triton_kernel: Enable fused contraction dispatch path.

        Returns:
            Initialized SimplicialLanguageModel with matched SwiGLU width.

        Raises:
            MissingDependencyError: If PyTorch is not installed.
        """
        NeuralDependencyGuard.require_torch()
        resolved_arch = (
            architecture
            if isinstance(architecture, RoutingArchitecture)
            else RoutingArchitecture.from_name(architecture)
        )
        router_cfg = SphericalRouterConfig(
            arity=arity,
            place_dim=place_dim,
            num_sweeps=num_sweeps,
            causal_window=causal_window,
            init_tau=init_tau,
            pricing_mode=pricing_mode,
            is_fixed_dilated=resolved_arch.uses_fixed_dilated_window(),
            is_zero_tau=resolved_arch.uses_zero_tau_control(),
            max_seq_len=max_seq_len,
            is_calibrated_pricing=is_calibrated_pricing,
            num_router_heads=num_router_heads,
            is_differentiable_routing=(
                is_differentiable_routing or resolved_arch.uses_differentiable_routing()
            ),
            can_use_triton_kernel=can_use_triton_kernel,
        )
        config = ModelConfig(
            architecture=resolved_arch,
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            router=router_cfg,
            max_seq_len=max_seq_len,
            out_classes=out_classes,
        )
        return SimplicialLanguageModel(config)
