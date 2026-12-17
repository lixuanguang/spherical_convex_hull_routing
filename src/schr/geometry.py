"""Sudakov-Fernique spherical width calibration and Cayley SO(m) simplicial geometry."""

from __future__ import annotations

# standard library imports
from collections.abc import Sequence
import math

# project library imports
from schr.config import RangeValidator, SimplicialContractionResult


class SudakovFerniqueCalibrator:
    """Analytical spherical Gaussian-width and wire-efficiency calibration routines."""

    DEFAULT_INTEGRATION_BOUND: float = 8.0

    @staticmethod
    def projection_constant(place_dim: int) -> float:
        """Compute the isotropic directional projection constant c_m on S^{m-1}.

        For any vector v in R^m and u uniform on S^{m-1}, E[|<u, v>|] = c_m ||v||_2,
        so normalizing empirical directional range by c_m aligns k=2 mean width with
        Euclidean chord distance.

        Args:
            place_dim: Ambient Euclidean placement dimension m >= 2.

        Returns:
            Projection normalization constant c_m.

        Raises:
            ValueError: If ``place_dim`` is less than 2.
        """
        RangeValidator.require_positive_int(place_dim, "place_dim", minimum=2)
        return math.exp(
            math.lgamma(0.5 * place_dim)
            - 0.5 * math.log(math.pi)
            - math.lgamma(0.5 * (place_dim + 1.0))
        )

    @staticmethod
    def standard_normal_cdf(z_value: float) -> float:
        """Evaluate the standard normal cumulative distribution function Phi(z).

        Args:
            z_value: Real-valued quantile argument.

        Returns:
            Probability P(Z <= z_value) for Z ~ N(0, 1).

        Raises:
            ValueError: If ``z_value`` is non-finite.
        """
        RangeValidator.require_finite_float(z_value, "z_value")
        return 0.5 * (1.0 + math.erf(z_value / math.sqrt(2.0)))

    @classmethod
    def expected_gaussian_range(
        cls,
        arity: int,
        quadrature_points: int = 400,
    ) -> float:
        """Integrate the expected range E[max_i Z_i - min_i Z_i] of k standard normals.

        Uses midpoint quadrature over [-8, 8] for the exact identity
        integral_{-inf}^{inf} (1 - Phi(z)^k - (1 - Phi(z))^k) dz via stdlib math.erf.

        Args:
            arity: Number of vertices k >= 2 in the simplex.
            quadrature_points: Number of uniform midpoint quadrature intervals.

        Returns:
            Expected Gaussian range E[R_k].

        Raises:
            ValueError: If ``arity < 2`` or ``quadrature_points < 10``.
        """
        RangeValidator.require_positive_int(arity, "arity", minimum=2)
        RangeValidator.require_positive_int(
            quadrature_points, "quadrature_points", minimum=10
        )
        bound = cls.DEFAULT_INTEGRATION_BOUND
        step = (2.0 * bound) / quadrature_points
        total = 0.0
        for idx in range(quadrature_points):
            z_coord = -bound + (idx + 0.5) * step
            phi = cls.standard_normal_cdf(z_coord)
            tail = 1.0 - phi
            total += 1.0 - (phi**arity) - (tail**arity)
        return total * step

    @classmethod
    def regular_simplex_wire_ratio(cls, arity: int) -> float:
        """Compute the Sudakov-Fernique regular-simplex pairwise-to-hull wire ratio.

        Evaluates C(k, 2) * E[R_2] / E[R_k] in the Gaussian calibration limit.

        Args:
            arity: Contraction arity k >= 2.

        Returns:
            Pairwise clique wire cost divided by normalized convex-hull mean width.

        Raises:
            ValueError: If ``arity < 2``.
        """
        RangeValidator.require_positive_int(arity, "arity", minimum=2)
        num_edges = 0.5 * arity * (arity - 1)
        range_two = cls.expected_gaussian_range(2)
        range_k = cls.expected_gaussian_range(arity)
        return (num_edges * range_two) / range_k

    @staticmethod
    def implied_spherical_cone_angle_deg(
        hull_width: float,
        wire_ratio: float,
        arity: int,
        place_dim: int,
    ) -> float:
        """Infer the average spherical cone angle (degrees) on sqrt(m) * S^{m-1}.

        Computes the mean pairwise chord length d = (hull_width * wire_ratio) / C(k, 2)
        and maps d on a sphere of radius sqrt(m) to arccos(1 - d^2 / (2m)) in degrees.

        Args:
            hull_width: Measured normalized convex-hull mean width W_bar(S).
            wire_ratio: Measured pairwise-to-hull ratio C_pair / W_bar(S).
            arity: Contraction arity k >= 2.
            place_dim: Ambient placement sphere dimension m >= 2.

        Returns:
            Implied mean pairwise angular aperture in degrees within [0.0, 180.0].

        Raises:
            ValueError: If parameters are non-finite, negative, or out of domain.
        """
        RangeValidator.require_finite_float(hull_width, "hull_width", minimum=0.0)
        RangeValidator.require_finite_float(wire_ratio, "wire_ratio", minimum=0.0)
        RangeValidator.require_positive_int(arity, "arity", minimum=2)
        RangeValidator.require_positive_int(place_dim, "place_dim", minimum=2)

        num_edges = 0.5 * arity * (arity - 1)
        mean_chord = (hull_width * wire_ratio) / num_edges
        cosine = 1.0 - (mean_chord * mean_chord) / (2.0 * place_dim)
        cosine_clamped = max(-1.0, min(1.0, cosine))
        return math.degrees(math.acos(cosine_clamped))

    @staticmethod
    def exact_mean_pairwise_distance(vertices: Sequence[Sequence[float]]) -> float:
        """Compute exact mean Euclidean distance across all k*(k-1)/2 unordered vertex pairs.

        Args:
            vertices: Sequence of ``k >= 2`` coordinate vectors of equal non-zero dimension.

        Returns:
            Arithmetic mean of pairwise Euclidean distances across all unordered pairs.

        Raises:
            ValueError: If fewer than 2 vertices are provided, coordinates are empty,
                dimensions are inconsistent, or any coordinate is non-finite.
        """
        num_vertices = len(vertices)
        if num_vertices < 2:
            raise ValueError(f"vertices must contain at least 2 points, got {num_vertices}.")
        dim = len(vertices[0])
        if dim == 0:
            raise ValueError("vertex coordinates must not be empty.")

        validated: list[tuple[float, ...]] = []
        for v_idx, vertex in enumerate(vertices):
            if len(vertex) != dim:
                raise ValueError(
                    f"vertices[{v_idx}] length ({len(vertex)}) != expected dimension ({dim})."
                )
            coords: list[float] = []
            for c_idx, val in enumerate(vertex):
                RangeValidator.require_finite_float(val, f"vertices[{v_idx}][{c_idx}]")
                coords.append(float(val))
            validated.append(tuple(coords))

        total_dist = 0.0
        for i in range(num_vertices):
            for j in range(i + 1, num_vertices):
                total_dist += math.dist(validated[i], validated[j])
        num_pairs = (num_vertices * (num_vertices - 1)) // 2
        return total_dist / num_pairs


class CayleyOrthogonalProjector:
    """Pure-Python SO(m) Cayley rotations, RoPE equivalence, and simplicial contractions."""

    PIVOT_TOLERANCE: float = 1e-12
    SKEW_TOLERANCE: float = 1e-9

    @classmethod
    def solve_linear_system(
        cls,
        matrix: Sequence[Sequence[float]],
        rhs: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, ...], ...]:
        """Solve A X = B via Gaussian elimination with partial pivoting.

        Args:
            matrix: Square coefficient matrix A of shape (m, m).
            rhs: Right-hand side matrix B of shape (m, p).

        Returns:
            Solution matrix X of shape (m, p) as immutable nested tuples.

        Raises:
            ValueError: If dimensions are inconsistent, empty, or A is singular.
        """
        dim = len(matrix)
        if dim == 0:
            raise ValueError("matrix must not be empty.")
        if len(rhs) != dim:
            raise ValueError(f"rhs row count ({len(rhs)}) must match matrix ({dim}).")
        rhs_cols = len(rhs[0])
        if rhs_cols == 0:
            raise ValueError("rhs must have at least one column.")

        aug: list[list[float]] = []
        for row_idx in range(dim):
            row_a = matrix[row_idx]
            row_b = rhs[row_idx]
            if len(row_a) != dim:
                raise ValueError(
                    f"matrix row {row_idx} has length {len(row_a)}, expected {dim}."
                )
            if len(row_b) != rhs_cols:
                raise ValueError(
                    f"rhs row {row_idx} has length {len(row_b)}, expected {rhs_cols}."
                )
            aug.append([float(v) for v in row_a] + [float(v) for v in row_b])

        for col in range(dim):
            pivot_row = col
            pivot_mag = abs(aug[col][col])
            for candidate in range(col + 1, dim):
                cand_mag = abs(aug[candidate][col])
                if cand_mag > pivot_mag:
                    pivot_mag = cand_mag
                    pivot_row = candidate
            if pivot_mag <= cls.PIVOT_TOLERANCE:
                raise ValueError(f"Singular linear system encountered at pivot column {col}.")
            if pivot_row != col:
                aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

            pivot_val = aug[col][col]
            for j in range(col, dim + rhs_cols):
                aug[col][j] /= pivot_val

            for row_idx in range(dim):
                if row_idx == col:
                    continue
                factor = aug[row_idx][col]
                if factor == 0.0:
                    continue
                for j in range(col, dim + rhs_cols):
                    aug[row_idx][j] -= factor * aug[col][j]

        return tuple(tuple(row[dim:]) for row in aug)

    @staticmethod
    def skew_symmetrize(
        raw_matrix: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, ...], ...]:
        """Project an arbitrary square matrix onto the skew-symmetric subspace so(m).

        Args:
            raw_matrix: Square matrix M of shape (m, m).

        Returns:
            Skew-symmetric matrix 0.5 * (M - M^T).

        Raises:
            ValueError: If ``raw_matrix`` is empty or non-square.
        """
        dim = len(raw_matrix)
        if dim == 0:
            raise ValueError("raw_matrix must not be empty.")
        for row_idx, row in enumerate(raw_matrix):
            if len(row) != dim:
                raise ValueError(
                    f"raw_matrix row {row_idx} has length {len(row)}, expected {dim}."
                )
        return tuple(
            tuple(
                0.5 * (float(raw_matrix[i][j]) - float(raw_matrix[j][i]))
                for j in range(dim)
            )
            for i in range(dim)
        )

    @classmethod
    def cayley_transform(
        cls,
        skew_matrix: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, ...], ...]:
        """Construct an orthogonal role rotation R = (I + S)^{-1}(I - S) in SO(m).

        Args:
            skew_matrix: Skew-symmetric generator matrix S with S^T = -S.

        Returns:
            Special orthogonal matrix R of shape (m, m) satisfying R^T R = I_m.

        Raises:
            ValueError: If ``skew_matrix`` is empty, non-square, or not skew-symmetric.
        """
        dim = len(skew_matrix)
        if dim == 0:
            raise ValueError("skew_matrix must not be empty.")
        for i in range(dim):
            if len(skew_matrix[i]) != dim:
                raise ValueError(
                    f"skew_matrix row {i} has length {len(skew_matrix[i])}, expected {dim}."
                )
        for i in range(dim):
            for j in range(i, dim):
                sym_sum = float(skew_matrix[i][j]) + float(skew_matrix[j][i])
                if abs(sym_sum) > cls.SKEW_TOLERANCE:
                    raise ValueError(
                        f"skew_matrix must satisfy S + S^T = 0; mismatch {sym_sum} at ({i}, {j})."
                    )

        lhs: list[list[float]] = []
        rhs: list[list[float]] = []
        for i in range(dim):
            lhs_row: list[float] = []
            rhs_row: list[float] = []
            for j in range(dim):
                eye_val = 1.0 if i == j else 0.0
                s_val = float(skew_matrix[i][j])
                lhs_row.append(eye_val + s_val)
                rhs_row.append(eye_val - s_val)
            lhs.append(lhs_row)
            rhs.append(rhs_row)
        return cls.solve_linear_system(lhs, rhs)

    @staticmethod
    def transpose_matrix(
        matrix: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, ...], ...]:
        """Transpose a non-empty rectangular matrix represented as nested sequences.

        Args:
            matrix: Input matrix of shape (rows, cols).

        Returns:
            Transposed matrix of shape (cols, rows).

        Raises:
            ValueError: If ``matrix`` is empty or ragged.
        """
        rows = len(matrix)
        if rows == 0:
            raise ValueError("matrix must not be empty.")
        cols = len(matrix[0])
        if cols == 0:
            raise ValueError("matrix rows must not be empty.")
        for row_idx, row in enumerate(matrix):
            if len(row) != cols:
                raise ValueError(f"Ragged matrix row {row_idx}: {len(row)} != {cols}.")
        return tuple(
            tuple(float(matrix[r][c]) for r in range(rows))
            for c in range(cols)
        )

    @staticmethod
    def matmul(
        matrix_a: Sequence[Sequence[float]],
        matrix_b: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, ...], ...]:
        """Multiply two dense matrices A (m x n) and B (n x p) in pure Python.

        Args:
            matrix_a: Left matrix of shape (m, n).
            matrix_b: Right matrix of shape (n, p).

        Returns:
            Product matrix A B of shape (m, p).

        Raises:
            ValueError: If matrices are empty, ragged, or inner dimensions disagree.
        """
        if not matrix_a or not matrix_b:
            raise ValueError("Input matrices must not be empty.")
        inner = len(matrix_a[0])
        if inner == 0 or len(matrix_b) != inner:
            raise ValueError(
                f"Incompatible matrix shapes: ({len(matrix_a)}, {inner}) and "
                f"({len(matrix_b)}, ...)."
            )
        cols_b = len(matrix_b[0])
        if cols_b == 0:
            raise ValueError("matrix_b rows must not be empty.")
        for r_a, row in enumerate(matrix_a):
            if len(row) != inner:
                raise ValueError(f"Ragged matrix_a row {r_a}.")
        for r_b, row in enumerate(matrix_b):
            if len(row) != cols_b:
                raise ValueError(f"Ragged matrix_b row {r_b}.")

        return tuple(
            tuple(
                sum(float(matrix_a[i][k]) * float(matrix_b[k][j]) for k in range(inner))
                for j in range(cols_b)
            )
            for i in range(len(matrix_a))
        )

    @staticmethod
    def rotate_vector(
        rotation: Sequence[Sequence[float]],
        vector: Sequence[float],
    ) -> tuple[float, ...]:
        """Apply matrix/rotation R to column vector p: R p.

        Args:
            rotation: Transformation matrix of shape (m, d).
            vector: Input vector of length d.

        Returns:
            Rotated vector R p of length m.

        Raises:
            ValueError: If dimensions are empty, ragged, or mismatched.
        """
        if not rotation:
            raise ValueError("rotation must not be empty.")
        dim = len(vector)
        for idx, row in enumerate(rotation):
            if len(row) != dim:
                raise ValueError(
                    f"rotation row {idx} length ({len(row)}) != vector length ({dim})."
                )
        return tuple(
            sum(float(row[j]) * float(vector[j]) for j in range(dim))
            for row in rotation
        )

    @staticmethod
    def dot_product(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        """Compute the Euclidean inner product <a, b>.

        Args:
            vec_a: First vector.
            vec_b: Second vector of equal dimension.

        Returns:
            Scalar Euclidean dot product.

        Raises:
            ValueError: If vectors differ in length.
        """
        if len(vec_a) != len(vec_b):
            raise ValueError(f"Vector lengths differ: {len(vec_a)} != {len(vec_b)}.")
        return sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))

    @classmethod
    def l2_norm(cls, vector: Sequence[float]) -> float:
        """Compute the Euclidean L2 norm ||v||_2.

        Args:
            vector: Real-valued vector.

        Returns:
            Non-negative L2 norm.
        """
        return math.sqrt(cls.dot_product(vector, vector))

    @staticmethod
    def apply_rotary_phase(
        vector: Sequence[float],
        position: float,
        base: float = 10000.0,
    ) -> tuple[float, ...]:
        """Apply rotary position phase rotation RoPE(x, position) to an even-dim vector.

        Matches the pairwise interleaved rotary convention used in RoPECausalAttention
        and RoleRotatedSimplicialRouter so <RoPE(q, t_i), RoPE(u, t_j)> equals
        <q, RoPE(u, -(t_i - t_j))>.

        Args:
            vector: Input vector with even dimension d >= 2.
            position: Scalar position or signed relative lag.
            base: Rotary frequency base theta_base > 0 (default 10000.0).

        Returns:
            Phase-rotated vector of identical dimension d.

        Raises:
            ValueError: If ``vector`` is empty, odd-dimensional, or ``base <= 0``.
        """
        dim = len(vector)
        if dim < 2 or dim % 2 != 0:
            raise ValueError(f"vector dimension must be even and >= 2, got {dim}.")
        RangeValidator.require_finite_float(float(position), "position")
        RangeValidator.require_finite_float(base, "base", minimum=0.0, is_strict_min=True)

        out: list[float] = [0.0] * dim
        pos_f = float(position)
        for pair_idx in range(0, dim, 2):
            inv_freq = 1.0 / (base ** (pair_idx / dim))
            angle = pos_f * inv_freq
            cos_val = math.cos(angle)
            sin_val = math.sin(angle)
            x_even = float(vector[pair_idx])
            x_odd = float(vector[pair_idx + 1])
            out[pair_idx] = x_even * cos_val - x_odd * sin_val
            out[pair_idx + 1] = x_odd * cos_val + x_even * sin_val
        return tuple(out)

    @classmethod
    def contract_simplicial_faces(
        cls,
        query_vector: Sequence[float],
        neighbor_vectors: Sequence[Sequence[float]],
        query_position: int,
        neighbor_positions: Sequence[int],
        role_gates: Sequence[Sequence[float]] | None = None,
        cp_weights: Sequence[float] | None = None,
        self_gate: Sequence[float] | None = None,
        base: float = 10000.0,
    ) -> SimplicialContractionResult:
        """Evaluate translation-invariant relative-lag full simplicial complex contraction.

        Maps each neighbor u_{j_s} into the query frame via lag (t_{j_s} - t_i), then
        contracts all 2^{k-1} - 1 non-empty faces via prod_s (1 + g_s * tilde_u_s) - 1
        plus the dedicated top (k - 1)-way Hadamard CP face.

        Args:
            query_vector: Anchor feature vector u_i of even dimension r.
            neighbor_vectors: Sequence of S = k - 1 neighbor vectors, each of length r.
            query_position: Causal index t_i of the anchor token.
            neighbor_positions: Causal indices t_{j_s} corresponding to each neighbor.
            role_gates: Optional per-role gates of shape (S, r); defaults to 1 / sqrt(S).
            cp_weights: Optional top-face CP channel weights of length r; defaults to 0.5.
            self_gate: Optional anchor modulation gate of length r; defaults to 0.5.
            base: Rotary phase base theta_base > 0.

        Returns:
            SimplicialContractionResult containing routed_message and anchored_summary.

        Raises:
            ValueError: If vector lengths, role counts, or position counts mismatch.
        """
        dim = len(query_vector)
        num_roles = len(neighbor_vectors)
        if dim < 2 or dim % 2 != 0:
            raise ValueError(f"query_vector dimension must be even and >= 2, got {dim}.")
        if num_roles < 1:
            raise ValueError("neighbor_vectors must contain at least one role neighbor.")
        if len(neighbor_positions) != num_roles:
            raise ValueError(
                f"neighbor_positions ({len(neighbor_positions)}) must match "
                f"neighbor_vectors ({num_roles})."
            )
        for role_idx, vec in enumerate(neighbor_vectors):
            if len(vec) != dim:
                raise ValueError(
                    f"neighbor_vectors[{role_idx}] length ({len(vec)}) != query_vector ({dim})."
                )

        default_role_gate = 1.0 / math.sqrt(num_roles)
        gates: tuple[tuple[float, ...], ...]
        if role_gates is None:
            gates = tuple(
                tuple(default_role_gate for _ in range(dim))
                for _ in range(num_roles)
            )
        else:
            if len(role_gates) != num_roles:
                raise ValueError("role_gates length must match neighbor_vectors.")
            for role_idx, g_row in enumerate(role_gates):
                if len(g_row) != dim:
                    raise ValueError(f"role_gates[{role_idx}] length must equal {dim}.")
            gates = tuple(tuple(float(v) for v in g_row) for g_row in role_gates)

        weights: tuple[float, ...]
        if cp_weights is None:
            weights = tuple(0.5 for _ in range(dim))
        else:
            if len(cp_weights) != dim:
                raise ValueError(f"cp_weights length ({len(cp_weights)}) != {dim}.")
            weights = tuple(float(v) for v in cp_weights)

        anchor_gate: tuple[float, ...]
        if self_gate is None:
            anchor_gate = tuple(0.5 for _ in range(dim))
        else:
            if len(self_gate) != dim:
                raise ValueError(f"self_gate length ({len(self_gate)}) != {dim}.")
            anchor_gate = tuple(float(v) for v in self_gate)

        shifted_neighbors: list[tuple[float, ...]] = []
        for vec, pos_j in zip(neighbor_vectors, neighbor_positions):
            relative_lag = float(pos_j - query_position)
            shifted_neighbors.append(
                cls.apply_rotary_phase(vec, position=relative_lag, base=base)
            )

        routed_list: list[float] = []
        summary_list: list[float] = []
        for channel in range(dim):
            face_product = 1.0
            top_product = 1.0
            for role_idx in range(num_roles):
                tilde_val = shifted_neighbors[role_idx][channel]
                face_product *= 1.0 + gates[role_idx][channel] * tilde_val
                top_product *= tilde_val
            routed_val = (face_product - 1.0) + (top_product * weights[channel])
            anchor_mod = 1.0 + anchor_gate[channel] * float(query_vector[channel])
            routed_list.append(routed_val)
            summary_list.append(routed_val * anchor_mod)

        return SimplicialContractionResult(
            routed_message=tuple(routed_list),
            anchored_summary=tuple(summary_list),
        )
