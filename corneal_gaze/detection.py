"""Pupil and corneal-reflection detection with difference-of-Gaussians filtering."""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context

import cv2
import numpy as np

TRACKED, NOT_DETECTED, UNREADABLE = 0, 1, 2

_CHUNK_FRAMES = 40


@dataclass
class DoGParameters:
    """Settings for one detection channel (pupil or LEDs).

    `max_distance` (px) and `min_area` (px^2) reject blobs that are too far from
    the marked position or too small. 0 turns either limit off.
    """

    power: float
    small_sigma: float
    large_sigma: float
    threshold: float
    min_area: float = 0
    max_distance: float = 0


def default_pupil_parameters():
    return DoGParameters(power=4, small_sigma=20, large_sigma=50, threshold=210)


def default_led_parameters():
    return DoGParameters(power=1, small_sigma=3, large_sigma=11, threshold=110)


@dataclass
class Marks:
    """Positions the user marked on the reference frame, in pixels."""

    pupil: tuple
    camera: tuple
    leds: dict
    reference_frame: int


@dataclass
class Tracking:
    """Per-frame detections. Undetected positions are NaN.

    `lamp_area` is the area of the largest bright reflection, normally that of
    an infrared flood lamp. It shrinks or disappears when the eyelid closes.
    """

    frame_idxs: np.ndarray
    pupil: np.ndarray
    pupil_area: np.ndarray
    camera: np.ndarray
    leds: dict
    status: np.ndarray
    reference_frame: int
    lamp_area: np.ndarray = None
    settings: dict = field(default_factory=dict)

    @property
    def reference_index(self):
        rows = np.flatnonzero(self.frame_idxs == self.reference_frame)
        if len(rows) == 0:
            raise ValueError(
                f"The reference frame ({self.reference_frame}) is outside the tracked section "
                f"({self.frame_idxs[0]}-{self.frame_idxs[-1]}). Track a section that includes it."
            )
        return int(rows[0])


def to_gray(frame):
    frame = np.asarray(frame, dtype=np.float64)
    return frame.mean(axis=2) if frame.ndim == 3 else frame


def _rescale(image):
    image = image - image.min()
    peak = image.max()
    return image / peak if peak > 0 else np.zeros_like(image)


def _blur(image, sigma):
    if sigma <= 0:
        return image
    size = 2 * int(4 * sigma + 0.5) + 1
    return cv2.GaussianBlur(image, (size, size), sigma, borderType=cv2.BORDER_REPLICATE)


def difference_of_gaussians(gray, parameters, invert):
    """Band-pass filter an image and rescale it to 0-255.

    `invert` makes dark regions bright, which is how the pupil is found.
    """
    image = _rescale(gray)
    if invert:
        image = 1 - image
    image = image**parameters.power
    band = _blur(image, parameters.small_sigma) - _blur(image, parameters.large_sigma)
    if np.ptp(band) < 1e-12:  # featureless frame
        return np.zeros_like(image)
    return _rescale(band) * 255


def filter_frame(frame, pupil_parameters, led_parameters):
    """Return (pupil DoG, pupil binary, LED DoG, LED binary) for display and detection."""
    gray = to_gray(frame)
    pupil = difference_of_gaussians(gray, pupil_parameters, invert=True).astype(np.uint8)
    leds = difference_of_gaussians(gray, led_parameters, invert=False)
    return (
        pupil,
        (pupil > pupil_parameters.threshold).astype(np.uint8) * 255,
        leds.astype(np.uint8),
        (leds > led_parameters.threshold).astype(np.uint8) * 255,
    )


class Blobs:
    """Connected components of a binary image."""

    def __init__(self, binary):
        _, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        self.areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
        self.centroids = centroids[1:]

    def nearest(self, point, min_area=0, max_distance=0):
        """Centroid (x, y) and area of the closest accepted blob, or NaNs."""
        distance = np.hypot(*(self.centroids - np.asarray(point, dtype=float)).T)
        accepted = self.areas >= min_area
        if max_distance > 0:
            accepted &= distance <= max_distance
        if not accepted.any():
            return np.full(2, np.nan), np.nan
        best = np.argmin(np.where(accepted, distance, np.inf))
        return self.centroids[best], self.areas[best]


def detect(frame, marks, pupil_parameters, led_parameters):
    """Locate the pupil and all marked reflections in one frame."""
    _, pupil_binary, _, led_binary = filter_frame(frame, pupil_parameters, led_parameters)
    limits = (led_parameters.min_area, led_parameters.max_distance)
    pupil, pupil_area = Blobs(pupil_binary).nearest(
        marks.pupil, pupil_parameters.min_area, pupil_parameters.max_distance
    )
    blobs = Blobs(led_binary)
    return {
        "pupil": pupil,
        "pupil_area": pupil_area,
        "camera": blobs.nearest(marks.camera, *limits)[0],
        "leds": {name: blobs.nearest(xy, *limits)[0] for name, xy in marks.leds.items()},
        "lamp_area": blobs.areas.max() if len(blobs.areas) else 0.0,
    }


def _track_chunk(video_path, start, stop, marks, pupil_parameters, led_parameters):
    cv2.setNumThreads(1)
    video = cv2.VideoCapture(str(video_path))
    video.set(cv2.CAP_PROP_POS_FRAMES, start)
    rows = []
    for index in range(start, stop):
        ok, frame = video.read()
        rows.append((index, detect(frame, marks, pupil_parameters, led_parameters) if ok else None))
    video.release()
    return rows


def default_workers():
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def video_frame_count(video_path):
    video = cv2.VideoCapture(str(video_path))
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) if video.isOpened() else 0
    video.release()
    if count < 1:
        raise OSError(f"Could not read a video from {video_path}")
    return count


def track_video(
    video_path,
    marks,
    pupil_parameters=None,
    led_parameters=None,
    first_frame=0,
    last_frame=None,
    workers=None,
    progress=None,
):
    """Track frames `first_frame` to `last_frame` (inclusive) of a video.

    `progress(done, total)` is called as frames finish; returning False cancels
    and makes this function return None. With more than one worker, scripts must
    call this from under `if __name__ == "__main__":`.
    """
    pupil_parameters = pupil_parameters or default_pupil_parameters()
    led_parameters = led_parameters or default_led_parameters()
    count = video_frame_count(video_path)
    last_frame = count - 1 if last_frame is None else min(int(last_frame), count - 1)
    first_frame = max(0, int(first_frame))
    if first_frame > last_frame:
        raise ValueError(f"No frames to track between {first_frame} and {last_frame}.")
    if not first_frame <= marks.reference_frame <= last_frame:
        raise ValueError(
            f"The section must include the reference frame ({marks.reference_frame}), "
            "where the pupil and LEDs were marked."
        )

    total = last_frame - first_frame + 1
    starts = range(first_frame, last_frame + 1, _CHUNK_FRAMES)
    jobs = [
        (video_path, s, min(s + _CHUNK_FRAMES, last_frame + 1), marks, pupil_parameters, led_parameters) for s in starts
    ]
    workers = max(1, int(workers or default_workers()))
    rows = []

    def report():
        return progress is None or progress(len(rows), total) is not False

    if workers == 1:
        for job in jobs:
            rows += _track_chunk(*job)
            if not report():
                return None
    else:
        # "spawn" behaves the same on every platform and is safe from a GUI process.
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(_track_chunk, *job) for job in jobs]
            for future in as_completed(futures):
                rows += future.result()
                if not report():
                    pool.shutdown(wait=True, cancel_futures=True)
                    return None

    rows.sort(key=lambda row: row[0])
    settings = {
        "pupil_parameters": asdict(pupil_parameters),
        "led_parameters": asdict(led_parameters),
        "first_frame": first_frame,
        "last_frame": last_frame,
    }
    return _collect(rows, marks, settings)


def _collect(rows, marks, settings):
    missing = np.full(2, np.nan)
    found = [r for _, r in rows]

    def column(get, default):
        return np.array([default if r is None else get(r) for r in found], dtype=float)

    tracking = Tracking(
        frame_idxs=np.array([index for index, _ in rows]),
        pupil=column(lambda r: r["pupil"], missing),
        pupil_area=column(lambda r: r["pupil_area"], np.nan),
        camera=column(lambda r: r["camera"], missing),
        leds={k: column(lambda r, k=k: r["leds"][k], missing) for k in marks.leds},
        status=np.full(len(rows), TRACKED),
        reference_frame=marks.reference_frame,
        lamp_area=column(lambda r: r["lamp_area"], np.nan),
        settings=settings,
    )
    lost = np.isnan(tracking.pupil[:, 0])
    for xy in tracking.leds.values():
        lost |= np.isnan(xy[:, 0])
    tracking.status[lost] = NOT_DETECTED
    tracking.status[[r is None for r in found]] = UNREADABLE
    return tracking
