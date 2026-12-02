import numpy as np
import pytest
from spekk import ops

from vbeam.geometry import Plane, polar_to_cartesian
from vbeam.geometry.util import get_rotation_matrix


@pytest.mark.parametrize("convention", ["el_az", "az_el"])
def test_from_origin_and_angles_matches_convention(convention):
    azimuth = ops.array(np.linspace(-0.6, 0.6, 5), ["tx"])
    elevation = 0.4
    plane = Plane.from_origin_and_angles(azimuth=azimuth, elevation=elevation, convention=convention)
    polar = ops.stack([azimuth, elevation + 0 * azimuth, 1 + 0 * azimuth], axis="az_el_depth")
    expected = np.asarray(ops.permute_dims(polar_to_cartesian(polar, convention=convention), ["tx", "xyz"]))

    bx, by, n = (np.asarray(ops.permute_dims(v, ["tx", "xyz"])) for v in (plane.basis_x, plane.basis_y, plane.normal))
    np.testing.assert_allclose(n, expected, atol=1e-12)
    np.testing.assert_allclose(np.cross(bx, by), n, atol=1e-12)
    for v in (bx, by, n):
        np.testing.assert_allclose(np.linalg.norm(v, axis=-1), 1, atol=1e-12)
    np.testing.assert_allclose(np.sum(bx * by, -1), 0, atol=1e-12)
    # basis_x points towards increasing azimuth
    d = Plane.from_origin_and_angles(azimuth=azimuth + 1e-6, elevation=elevation, convention=convention).normal
    assert np.all(np.sum(np.asarray(ops.permute_dims(d - plane.normal, ["tx", "xyz"])) * bx, -1) > 0)


@pytest.mark.parametrize("convention", ["el_az", "az_el"])
def test_from_origin_and_angles_unchanged_at_zero_elevation(convention):
    plane = Plane.from_origin_and_angles(azimuth=0.3, elevation=0.0, convention=convention)
    old = get_rotation_matrix(azimuth=0.3, elevation=0.0)
    for new, ref in zip((plane.basis_x, plane.basis_y, plane.normal), old):
        np.testing.assert_allclose(np.asarray(new), np.asarray(ref), atol=1e-12)
