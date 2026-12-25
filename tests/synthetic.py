"""A simulated eye with known gaze, used by the tests.

The pupil centre is drawn on the corneal sphere.
"""

import cv2
import numpy as np

from corneal_gaze.detection import NOT_DETECTED, TRACKED, Marks, Tracking
from corneal_gaze.geometry import apparent_midpoint, eye_angles_to_cartesian, parse_points

SIZE = (440, 520)  # height, width
AXIS = np.array([240.0, 190.0])  # image position of the optical axis
RADIUS = 180.0  # corneal radius in pixels
CAMERA_LED_OFFSET = np.array([-7.3, 5.6])  # camera reflection minus optical axis
LAMP_BOX = ((190, 370), (300, 410))


def point(label, tag, x, y, z):
    return {"label": label, "tag": tag, "coordinates": {"x": x, "y": y, "z": z}}


POINTS = [
    point("eye", "E", 0, 0, 14.25),
    point("camera", "C", -3.95, 3.97, 24.25),
    point("nw", "F", -9.5, -3.5, 30.0),
    point("se", "F", -1.4, 7.05, 11.75),
    point("sw", "F", -11.91, -5.67, 11.75),
]
GEOMETRY = parse_points(POINTS)


def to_pixels(angles):
    """Orthographic image of a point on the corneal sphere (image y points down)."""
    xy = eye_angles_to_cartesian(angles)[..., :2]
    return AXIS + RADIUS * xy * [1, -1]


def true_gaze(n):
    """Smooth eye-frame gaze (elevation, azimuth) in radians."""
    t = np.linspace(0, 4 * np.pi, n)
    return np.radians(np.column_stack([-6 + 5 * np.sin(1.7 * t), 4 + 9 * np.sin(t)]))


def make_tracking(n=200, noise=0.0, seed=0):
    """Tracking results as they would come from a perfect detector."""
    rng = np.random.default_rng(seed)
    gaze = true_gaze(n)

    def jitter(xy):
        return np.broadcast_to(xy, (n, 2)) + rng.normal(0, noise, (n, 2)) if noise else np.tile(xy, (n, 1))

    tracking = Tracking(
        frame_idxs=np.arange(n),
        pupil=to_pixels(gaze) + (rng.normal(0, noise, (n, 2)) if noise else 0),
        pupil_area=np.full(n, 1000.0),
        camera=jitter(AXIS + CAMERA_LED_OFFSET),
        leds={k: jitter(to_pixels(apparent_midpoint(a))) for k, a in GEOMETRY.led_angles.items()},
        status=np.full(n, TRACKED),
        reference_frame=0,
        lamp_area=np.full(n, 900.0),
    )
    return tracking, np.degrees(gaze)


def lose(tracking, rows, *leds):
    for name in leds:
        tracking.leds[name][rows] = np.nan
    tracking.status[rows] = NOT_DETECTED


def draw_frame(gaze, blink=False):
    shift = 4  # sub-pixel drawing
    scale = 2**shift

    def at(xy):
        return tuple(int(round(v * scale)) for v in xy)

    image = np.full(SIZE, 120, np.uint8)
    if blink:  # closed lid: only fur, far from the marked positions
        cv2.circle(image, (490, 30), 5, 255, -1)
        cv2.circle(image, (30, 410), 25, 20, -1)
    else:
        cv2.circle(image, at(to_pixels(gaze)), 34 * scale, 20, -1, cv2.LINE_AA, shift)
        cv2.rectangle(image, *LAMP_BOX, 255, -1)
        for angle in GEOMETRY.led_angles.values():
            cv2.circle(image, at(to_pixels(apparent_midpoint(angle))), 4 * scale, 255, -1, cv2.LINE_AA, shift)
        cv2.circle(image, at(AXIS + CAMERA_LED_OFFSET), 4 * scale, 255, -1, cv2.LINE_AA, shift)
    return cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 0.8), cv2.COLOR_GRAY2BGR)


def make_video(path, n=60, blinks=()):
    gaze = true_gaze(n)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, SIZE[::-1])
    assert writer.isOpened()
    for i in range(n):
        writer.write(draw_frame(gaze[i], blink=i in blinks))
    writer.release()
    marks = Marks(
        pupil=tuple(to_pixels(gaze[0])),
        camera=tuple(AXIS + CAMERA_LED_OFFSET),
        leds={k: tuple(to_pixels(apparent_midpoint(a))) for k, a in GEOMETRY.led_angles.items()},
        reference_frame=0,
    )
    return marks, np.degrees(gaze)
