"""Unit tests for Sudakov-Fernique calibration and Cayley SO(m) simplicial geometry."""

from __future__ import annotations

# standard library imports
import math
import unittest

# project library imports
from schr import (
    CayleyOrthogonalProjector,
    SudakovFerniqueCalibrator,
)


class TestSudakovFerniqueCalibrator(unittest.TestCase):
    """Tests for analytical Gaussian-width and spherical cone-angle calibration."""

    def test_projection_constant_matches_closed_form(self) -> None:
        """Verify isotropic projection constants c_2 and c_4 match exact Gamma ratios."""
        self.assertAlmostEqual(
            SudakovFerniqueCalibrator.projection_constant(2),
            2.0 / math.pi,
            places=12,
        )
        self.assertAlmostEqual(
            SudakovFerniqueCalibrator.projection_constant(4),
            4.0 / (3.0 * math.pi),
            places=12,
        )
        with self.assertRaises(ValueError):
            SudakovFerniqueCalibrator.projection_constant(1)

    def test_expected_gaussian_range_values(self) -> None:
        """Verify numerical Gaussian range matches exact values for k in {2, 3, 4, 6}."""
        expected_by_arity: tuple[tuple[int, float], ...] = (
            (2, 2.0 / math.sqrt(math.pi)),
            (3, 3.0 / math.sqrt(math.pi)),
            (4, 2.05875075),
            (6, 2.53441272),
        )
        for arity, expected_val in expected_by_arity:
            computed = SudakovFerniqueCalibrator.expected_gaussian_range(arity)
            self.assertAlmostEqual(computed, expected_val, places=6)

    def test_regular_simplex_wire_ratios(self) -> None:
        """Verify regular-simplex pairwise-to-hull wire ratios across arities."""
        self.assertAlmostEqual(
            SudakovFerniqueCalibrator.regular_simplex_wire_ratio(2), 1.0, places=6
        )
        self.assertAlmostEqual(
            SudakovFerniqueCalibrator.regular_simplex_wire_ratio(3), 2.0, places=6
        )
        self.assertAlmostEqual(
            SudakovFerniqueCalibrator.regular_simplex_wire_ratio(4), 3.288536, places=5
        )
        self.assertAlmostEqual(
            SudakovFerniqueCalibrator.regular_simplex_wire_ratio(6), 6.678347, places=5
        )

    def test_implied_spherical_cone_angle_separation(self) -> None:
        """Verify priced convex-hull routing spans a tighter spherical cone than dilated."""
        priced_deg = SudakovFerniqueCalibrator.implied_spherical_cone_angle_deg(
            hull_width=1.437,
            wire_ratio=3.29,
            arity=4,
            place_dim=4,
        )
        dilated_deg = SudakovFerniqueCalibrator.implied_spherical_cone_angle_deg(
            hull_width=4.348,
            wire_ratio=3.31,
            arity=4,
            place_dim=4,
        )
        self.assertAlmostEqual(priced_deg, 22.724, places=2)
        self.assertAlmostEqual(dilated_deg, 73.694, places=2)
        self.assertLess(priced_deg, dilated_deg)
        self.assertEqual(
            SudakovFerniqueCalibrator.implied_spherical_cone_angle_deg(0.0, 3.29, 4, 4),
            0.0,
        )

    def test_exact_mean_pairwise_distance_and_validation(self) -> None:
        """Verify exact unordered pairwise Euclidean distance across k>=2 vertices."""
        self.assertAlmostEqual(
            SudakovFerniqueCalibrator.exact_mean_pairwise_distance(((0.0, 0.0), (3.0, 4.0))),
            5.0,
            places=12,
        )
        equilateral = (
            (0.0, 0.0),
            (1.0, 0.0),
            (0.5, 0.5 * math.sqrt(3.0)),
        )
        self.assertAlmostEqual(
            SudakovFerniqueCalibrator.exact_mean_pairwise_distance(equilateral),
            1.0,
            places=12,
        )
        regular_tetrahedron = (
            (1.0, 1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0, 1.0),
            (-1.0, 1.0, -1.0, 1.0),
            (-1.0, -1.0, 1.0, 1.0),
        )
        self.assertAlmostEqual(
            SudakovFerniqueCalibrator.exact_mean_pairwise_distance(regular_tetrahedron),
            2.0 * math.sqrt(2.0),
            places=12,
        )
        self.assertEqual(
            SudakovFerniqueCalibrator.exact_mean_pairwise_distance(((1.0, 2.0), (1.0, 2.0))),
            0.0,
        )

        for bad_vertices in (
            (),
            ((1.0, 2.0),),
            ((), ()),
            ((1.0, 2.0), (1.0,)),
            ((float("nan"), 0.0), (1.0, 0.0)),
        ):
            with self.assertRaises(ValueError):
                SudakovFerniqueCalibrator.exact_mean_pairwise_distance(bad_vertices)


class TestCayleyOrthogonalProjector(unittest.TestCase):
    """Tests for SO(m) Cayley rotations, RoPE equivalence, and simplicial invariance."""

    def test_cayley_transform_preserves_orthogonality_and_norm(self) -> None:
        """Verify R = (I + S)^{-1}(I - S) satisfies R^T R = I_m and ||R p|| = ||p||."""
        raw = (
            (0.2, -0.7, 0.4, -0.15),
            (0.5, 0.1, -0.6, 0.9),
            (-0.3, 0.8, -0.2, -0.5),
            (0.6, -0.4, 0.25, 0.3),
        )
        skew = CayleyOrthogonalProjector.skew_symmetrize(raw)
        rot = CayleyOrthogonalProjector.cayley_transform(skew)
        rot_t = CayleyOrthogonalProjector.transpose_matrix(rot)
        gram = CayleyOrthogonalProjector.matmul(rot_t, rot)

        for row_idx in range(4):
            for col_idx in range(4):
                target = 1.0 if row_idx == col_idx else 0.0
                self.assertAlmostEqual(gram[row_idx][col_idx], target, places=12)

        vec = (1.25, -0.75, 2.0, -0.5)
        rotated_vec = CayleyOrthogonalProjector.rotate_vector(rot, vec)
        self.assertAlmostEqual(
            CayleyOrthogonalProjector.l2_norm(rotated_vec),
            CayleyOrthogonalProjector.l2_norm(vec),
            places=12,
        )

    def test_cayley_rejects_non_skew_and_singular_systems(self) -> None:
        """Verify non-skew generators and singular linear systems raise ValueError."""
        with self.assertRaises(ValueError):
            CayleyOrthogonalProjector.cayley_transform(((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            CayleyOrthogonalProjector.solve_linear_system(
                ((1.0, 2.0), (2.0, 4.0)),
                ((1.0,), (2.0,)),
            )

    def test_rotary_phase_dot_product_equivalence(self) -> None:
        """Verify <RoPE(q, t_i), RoPE(u, t_j)> equals <q, RoPE(u, -(t_i - t_j))>."""
        query = (0.4, -1.2, 0.7, 0.3, -0.8, 1.1, 0.2, -0.5)
        key_vec = (-0.9, 0.6, 1.4, -0.2, 0.5, -0.7, 1.3, 0.8)
        for pos_i, pos_j in ((37, 12), (219, 105), (511, 510)):
            q_rot = CayleyOrthogonalProjector.apply_rotary_phase(query, pos_i)
            u_rot = CayleyOrthogonalProjector.apply_rotary_phase(key_vec, pos_j)
            abs_dot = CayleyOrthogonalProjector.dot_product(q_rot, u_rot)

            rel_lag = -(pos_i - pos_j)
            u_rel = CayleyOrthogonalProjector.apply_rotary_phase(key_vec, rel_lag)
            rel_dot = CayleyOrthogonalProjector.dot_product(query, u_rel)
            self.assertAlmostEqual(abs_dot, rel_dot, places=12)

    def test_simplicial_contraction_translation_invariance_and_subfaces(self) -> None:
        """Verify relative-lag full simplicial contraction is translation invariant."""
        anchor = (0.5, -0.4, 0.9, 0.1, -0.7, 0.3)
        neighbors = (
            (1.1, 0.2, -0.5, 0.8, 0.4, -0.6),
            (-0.3, 0.7, 0.6, -0.9, 0.2, 0.5),
            (0.8, -0.5, 0.3, 0.4, -0.6, 0.9),
        )
        base_pos = 42
        base_nbr_pos = (11, 29, 40)
        baseline = CayleyOrthogonalProjector.contract_simplicial_faces(
            query_vector=anchor,
            neighbor_vectors=neighbors,
            query_position=base_pos,
            neighbor_positions=base_nbr_pos,
        )

        for shift in (1, 19, 4096):
            shifted = CayleyOrthogonalProjector.contract_simplicial_faces(
                query_vector=anchor,
                neighbor_vectors=neighbors,
                query_position=base_pos + shift,
                neighbor_positions=tuple(pos + shift for pos in base_nbr_pos),
            )
            for idx in range(len(anchor)):
                self.assertAlmostEqual(
                    baseline.routed_message[idx],
                    shifted.routed_message[idx],
                    places=12,
                )
                self.assertAlmostEqual(
                    baseline.anchored_summary[idx],
                    shifted.anchored_summary[idx],
                    places=12,
                )

        # Verify lower-order faces remain active when one neighbor is zeroed
        sparse_neighbors = (neighbors[0], neighbors[1], (0.0,) * 6)
        partial = CayleyOrthogonalProjector.contract_simplicial_faces(
            query_vector=anchor,
            neighbor_vectors=sparse_neighbors,
            query_position=base_pos,
            neighbor_positions=base_nbr_pos,
        )
        nonzero_magnitude = sum(abs(val) for val in partial.routed_message)
        self.assertGreater(nonzero_magnitude, 0.1)


if __name__ == "__main__":
    unittest.main()
