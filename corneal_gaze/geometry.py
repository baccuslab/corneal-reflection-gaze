"""Rig geometry and the pixel-to-angle model.

Coordinate systems (see docs/coordinate_systems.md):

world
    Right-handed Cartesian frame of the rig: x lateral, y depth, z up. Any
    length unit works as long as every position uses the same one.
eye
    Centred on the eye, z axis pointing at the camera. Directions are given as
    (elevation, azimuth) relative to that axis.
image
    Pixel coordinates (x, y) in the video frame.

All angles in this module are in radians.
"""

from dataclasses import dataclass, field

import numpy as np
import yaml

ROLES = {"E": "eye", "C": "camera", "F": "LED"}

# Below this LED-to-camera pixel displacement the pupil/LED ratio is undefined.
MIN_LED_DISPLACEMENT_PX = 1e-6


class GeometryError(ValueError):
    """The geometry file is incomplete or cannot define an eye coordinate frame."""


@dataclass
class Geometry:
    """Positions of the camera and LEDs relative to the eye, in world axes."""

    camera: np.ndarray
    leds: dict = field(default_factory=dict)

    @property
    def basis(self):
        return compute_eye_basis(self.camera)

    @property
    def led_angles(self):
        basis = self.basis
        return {name: led_angles(xyz, basis) for name, xyz in self.leds.items()}


def parse_points(points):
    """Build a `Geometry` from the list of labelled points in a geometry file."""
    if not isinstance(points, list):
        raise GeometryError("A geometry file must contain a list of points.")
    eye, camera, leds = [], [], {}
    for point in points:
        try:
            label = str(point["label"])
            xyz = np.array([float(point["coordinates"][axis]) for axis in "xyz"])
        except (KeyError, TypeError, ValueError) as error:
            raise GeometryError(f"Could not read point {point!r}: {error}") from error
        role = point.get("tag")
        if role == "E":
            eye.append(xyz)
        elif role == "C":
            camera.append(xyz)
        elif role == "F":
            if label in leds:
                raise GeometryError(f"Two LEDs are both named '{label}'.")
            leds[label] = xyz
    if len(eye) != 1 or len(camera) != 1:
        raise GeometryError(
            "A geometry needs exactly one point tagged E (eye) and one tagged C (camera); "
            f"found {len(eye)} and {len(camera)}."
        )
    if not leds:
        raise GeometryError("A geometry needs at least one point tagged F (fiducial LED).")
    geometry = Geometry(camera[0] - eye[0], {k: v - eye[0] for k, v in leds.items()})
    compute_eye_basis(geometry.camera)  # raises if the frame is undefined
    return geometry


def load_geometry(path):
    with open(path) as file:
        return parse_points(yaml.safe_load(file))


def compute_eye_basis(camera):
    """Rows are the eye-frame x, y and z axes in world coordinates.

    z points from the eye to the camera, x is horizontal, y completes the
    right-handed set. This assumes the camera has no roll: the image's
    horizontal axis must be level.
    """
    z = np.asarray(camera, dtype=float)
    x = np.cross([z[0], z[1], 0.0], [0.0, 0.0, -1.0])
    if np.linalg.norm(x) < 1e-9:
        raise GeometryError("The camera is directly above or below the eye, so the horizontal image axis is undefined.")
    y = np.cross(z, x)
    return np.array([v / np.linalg.norm(v) for v in (x, y, z)])


def cartesian_to_eye_angles(xyz):
    x, y, z = np.moveaxis(np.asarray(xyz, dtype=float), -1, 0)
    return np.stack([np.arctan2(y, np.hypot(x, z)), np.arctan2(x, z)], axis=-1)


def eye_angles_to_cartesian(angles):
    elevation, azimuth = np.moveaxis(np.asarray(angles, dtype=float), -1, 0)
    return np.stack(
        [
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
            np.cos(elevation) * np.cos(azimuth),
        ],
        axis=-1,
    )


def led_angles(led, basis):
    """(elevation, azimuth) of an eye-centred LED position in the eye frame."""
    return cartesian_to_eye_angles(np.asarray(led, dtype=float) @ basis.T)


def apparent_midpoint(led_angle):
    """Direction in which the LED's corneal reflection appears.

    This is the direction of the chord midpoint between the LED and the camera
    axis on the unit sphere.
    """
    return cartesian_to_eye_angles((eye_angles_to_cartesian(led_angle) + np.array([0.0, 0.0, 1.0])) / 2)


def _bounded_arcsin(value, clip):
    if clip:
        return np.arcsin(np.clip(value, -1, 1))
    return np.arcsin(np.where(np.abs(value) <= 1, value, np.nan))


def _ratio(numerator, denominator):
    denominator = np.asarray(denominator, dtype=float)
    safe = np.where(np.abs(denominator) < MIN_LED_DISPLACEMENT_PX, np.nan, denominator)
    return numerator / safe


def gaze_elevation(pupil_y, led_y, camera_y, led_angle, clip=True):
    mid_el, _ = apparent_midpoint(led_angle)
    return _bounded_arcsin(_ratio(pupil_y - camera_y, led_y - camera_y) * np.sin(mid_el), clip)


def gaze_azimuth(pupil_x, led_x, camera_x, elevation, led_angle, clip=True):
    mid_el, mid_az = apparent_midpoint(led_angle)
    cos_el = np.maximum(np.cos(elevation), 1e-12)
    ratio = _ratio((pupil_x - camera_x) / cos_el, (led_x - camera_x) / np.cos(mid_el))
    return _bounded_arcsin(ratio * np.sin(mid_az), clip)


def gaze_angles(pupil, led, camera, led_angle, clip=True):
    """Eye-frame gaze (elevation, azimuth) from pixel positions of shape (..., 2).

    `camera` is the image position of the optical axis. With `clip` the arcsine
    arguments are limited to [-1, 1]; otherwise out-of-range values become NaN.
    """
    pupil, led, camera = (np.asarray(a, dtype=float) for a in (pupil, led, camera))
    elevation = gaze_elevation(pupil[..., 1], led[..., 1], camera[..., 1], led_angle, clip)
    azimuth = gaze_azimuth(pupil[..., 0], led[..., 0], camera[..., 0], elevation, led_angle, clip)
    return np.stack([elevation, azimuth], axis=-1)


def eye_to_world(angles, basis):
    """Convert eye-frame gaze to world (elevation, azimuth).

    World elevation is measured up from the horizontal plane. World azimuth is
    measured from +x (lateral) towards +y (depth).
    """
    x, y, z = np.moveaxis(eye_angles_to_cartesian(angles) @ basis, -1, 0)
    return np.stack([np.arctan2(z, np.hypot(x, y)), np.arctan2(y, x)], axis=-1)
