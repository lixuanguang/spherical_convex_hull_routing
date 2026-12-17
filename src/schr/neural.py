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
        return normed.to(x.dtype) * self.weight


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

        cos = cos_cached[:, :, :seq_len, :].to(x.dtype)
        sin = sin_cached[:, :, :seq_len, :].to(x.dtype)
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

        y = nn_functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.w_o(y.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model))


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
            y = nn_functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            self._ensure_window_mask(seq_len=seq_len, device=x.device)
            attn_mask = self.window_mask_cached[:seq_len, :seq_len]
            y = nn_functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=False,
            )
        return self.w_o(y.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model))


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

    def spherical_coords(self, x: torch.Tensor) -> torch.Tensor:
        """Map token states onto sqrt(m) * S^{m-1} with causal sinusoidal anchor.

        Args:
            x: Input hidden states of shape ``(batch, seq_len, d_model)``.

        Returns:
            Spherical coordinates of shape ``(batch, seq_len, place_dim)``.
        """
        seq_len = x.shape[1]
        self._ensure_pos_anchor(seq_len=seq_len, device=x.device)
        raw = self.w_pos(x).float() + self.time_anchor_weight * self.pos_anchor[:seq_len].unsqueeze(
            0
        )
        return nn_functional.normalize(raw, p=2, dim=-1) * math.sqrt(self.place_dim)

    def normalized_mean_width(self, coords: torch.Tensor) -> torch.Tensor:
        """Estimate Sudakov-Fernique calibrated mean width W_bar(S) of simplex vertices.

        Args:
            coords: Vertex coordinates of shape ``(..., arity, place_dim)``.

        Returns:
            Normalized mean width tensor of shape ``(...,)``.
        """
        proj = torch.matmul(coords, self.unit_dirs)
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

        metric_scales = nn_functional.softplus(self.raw_metric_scales)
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
            else nn_functional.softplus(self.raw_tau)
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


class RoleRotatedSimplicialRouter(_ModuleBase):
    """SCHR-Simplicial: Cayley SO(m) role-rotated causal spacetime full-simplicial router."""

    def __init__(
        self,
        d_model: int,
        config: SphericalRouterConfig | None = None,
    ) -> None:
        """Initialize Cayley role generators, log-lag horizons, and relative-lag RoPE cache.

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

        init_raw_tau = math.log(math.expm1(max(router_cfg.init_tau, 1e-4)))
        self.raw_tau = nn.Parameter(torch.tensor(init_raw_tau, dtype=torch.float32))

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
        self.raw_time_lambdas = nn.Parameter(torch.tensor(raw_lams, dtype=torch.float32))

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
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.rank, 2, dtype=torch.float32) / self.rank)
        )
        neg_lags = -torch.arange(max_lag_len + 1, dtype=torch.float32)
        freqs = torch.outer(neg_lags, inv_freq)
        emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
        self.register_buffer("rel_cos_cached", emb.cos(), persistent=False)
        self.register_buffer("rel_sin_cached", emb.sin(), persistent=False)

        pair_indices = torch.triu_indices(self.arity, self.arity, offset=1)
        self.register_buffer("pair_i", pair_indices[0], persistent=False)
        self.register_buffer("pair_j", pair_indices[1], persistent=False)

        self.is_recording_wire_telemetry = False
        self.last_wire_telemetry: WireTelemetry | None = None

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
        proj = torch.matmul(coords, self.unit_dirs)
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

        metric_scales = nn_functional.softplus(self.raw_metric_scales)
        sqrt_scales = metric_scales.sqrt().view(1, num_sweeps, 1, 1, m_dim)
        time_lambdas = nn_functional.softplus(self.raw_time_lambdas).view(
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

        nbr_u = (
            torch.gather(
                u,
                dim=1,
                index=seq_idx_flat.unsqueeze(-1).expand(
                    batch_size, seq_len * num_sweeps * num_roles, rank
                ),
            )
            .view(batch_size, seq_len, num_sweeps, num_roles, rank)
            .permute(0, 2, 1, 3, 4)
        )

        lag_idx = (w_past - topk_idx).clamp(0, self.rel_cos_cached.size(0) - 1)
        cos_rel = self.rel_cos_cached[lag_idx]
        sin_rel = self.rel_sin_cached[lag_idx]
        tilde_u = RoPECausalAttention.apply_rotary_embedding(nbr_u.float(), cos_rel, sin_rel)
        tilde_u = torch.where(valid_nbr.unsqueeze(-1), tilde_u, torch.zeros_like(tilde_u))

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

        role_u = tilde_u * self.role_gates.float().view(1, 1, 1, num_roles, rank)
        all_faces = torch.prod(1.0 + role_u, dim=-2) - 1.0
        all_valid = valid_nbr.all(dim=-1, keepdim=True).float()
        top_face = tilde_u.prod(dim=-2) * self.cp_weights.float()
        msg_i = all_faces + all_valid * top_face

        anchor_mod = (1.0 + self.self_gate.float() * u.float()).unsqueeze(1)
        summary = msg_i * anchor_mod

        tau_eff = nn_functional.softplus(self.raw_tau) * math.sqrt(4.0 / m_dim)
        logits = (q.float().unsqueeze(1) * summary).sum(dim=-1) / math.sqrt(rank) - (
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

        routed = (gamma.unsqueeze(-1) * msg_i).sum(dim=1).to(x.dtype)
        return self.w_o(self.post_norm(routed))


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

        router_cfg = SphericalRouterConfig(
            arity=config.router.arity,
            place_dim=config.router.place_dim,
            num_sweeps=config.router.num_sweeps,
            causal_window=config.router.causal_window,
            num_width_dirs=config.router.num_width_dirs,
            init_tau=config.router.init_tau,
            pricing_mode=config.router.pricing_mode,
            is_fixed_dilated=config.architecture.uses_fixed_dilated_window(),
            is_zero_tau=config.architecture.uses_zero_tau_control(),
            is_naive_unfold=config.router.is_naive_unfold,
            max_seq_len=max(config.router.max_seq_len, config.max_seq_len),
        )

        blocks = []
        for layer_idx in range(config.n_layers):
            if config.is_sliding_window_layer(layer_idx):
                mixer: _ModuleBase = SlidingWindowRoPECausalAttention(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    window_size=config.router.causal_window,
                    max_seq_len=config.max_seq_len,
                )
            elif config.is_higher_order_layer(layer_idx):
                if config.architecture.uses_simplicial_spacetime():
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
            if hasattr(block.mixer, "w_o"):
                block.mixer.w_o.weight.data.mul_(depth_scale)
            block.mlp.w_down.weight.data.mul_(depth_scale)

    def non_embedding_params(self) -> int:
        """Count exact trainable non-embedding, non-head parameters.

        Returns:
            Total parameter elements excluding token embeddings and output head.
        """
        emb_ids = {id(self.tok_emb.weight), id(self.head.weight)}
        return sum(param.numel() for param in self.parameters() if id(param) not in emb_ids)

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
