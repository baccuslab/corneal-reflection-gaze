from pathlib import Path

import numpy as np
import pytest
from synthetic import POINTS, point

from corneal_gaze import geometry as g

RIG = Path(__file__).parents[1] / "geometries" / "example_rig.yaml"


def test_matches_the_worked_example_in_the_preprint():
    rig = g.load_geometry(RIG)
    expected = [[-0.7089, -0.7053, 0], [0.6154, -0.6185, 0.4886], [-0.3446, 0.3464, 0.8725]]
    np.testing.assert_allclose(rig.basis, expected, atol=5e-4)
    np.testing.assert_allclose(np.degrees(rig.led_angles["ne"]), [-1.18, -14.19], atol=0.02)
    np.testing.assert_allclose(np.degrees(g.apparent_midpoint(rig.led_angles["ne"])), [-0.59, -7.10], atol=0.02)


def test_basis_is_right_handed_and_orthonormal():
    basis = g.compute_eye_basis([1.0, -2.0, 0.5])
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(basis), 1)


def test_reference_points_of_the_pixel_mapping():
    angle = np.radians([-20.0, 30.0])
    camera, led = [100.0, 100.0], [130.0, 120.0]
    np.testing.assert_allclose(g.gaze_angles(camera, led, camera, angle), 0, atol=1e-12)
    np.testing.assert_allclose(g.gaze_angles(led, led, camera, angle), g.apparent_midpoint(angle), atol=1e-12)


def test_out_of_range_values_are_clipped_or_nan():
    args = ([500.0, 500.0], [130.0, 120.0], [100.0, 100.0], np.radians([-60.0, 60.0]))
    assert np.isfinite(g.gaze_angles(*args)).all()
    assert np.isnan(g.gaze_angles(*args, clip=False)).all()


def test_world_conversion_of_the_camera_axis():
    camera = np.array([-3.0, 4.0, 5.0])
    elevation, azimuth = g.eye_to_world(np.zeros(2), g.compute_eye_basis(camera))
    assert np.isclose(elevation, np.arctan2(5, 5))
    assert np.isclose(azimuth, np.arctan2(4, -3))


@pytest.mark.parametrize(
    "points, message",
    [
        (POINTS[1:], "exactly one point tagged E"),
        (POINTS[:2], "at least one"),
        ([*POINTS, point("se", "F", 1, 1, 1)], "both named"),
        ([{"label": "x"}], "Could not read"),
        ([point("e", "E", 0, 0, 0), point("c", "C", 0, 0, 5), point("a", "F", 1, 1, 1)], "directly above"),
        ("text", "list of points"),
    ],
)
def test_bad_geometry_is_rejected(points, message):
    with pytest.raises(g.GeometryError, match=message):
        g.parse_points(points)
