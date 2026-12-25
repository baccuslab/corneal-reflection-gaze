"""Reading and writing the HDF5 files. The layout is described in docs/file_formats.md."""

import json
from dataclasses import asdict

import h5py
import numpy as np

from . import __version__
from .detection import Tracking

TRACKING_SUFFIX = "_tracking.h5"
GAZE_SUFFIX = "_gaze.h5"


def save_tracking(path, tracking):
    with h5py.File(path, "w") as file:
        file.attrs["software_version"] = __version__
        file.attrs["reference_frame"] = tracking.reference_frame
        file.attrs["settings"] = json.dumps(tracking.settings)
        file["frame_idxs"] = tracking.frame_idxs
        file["status"] = tracking.status
        file["status"].attrs["meaning"] = "0 tracked, 1 pupil or LED not detected, 2 frame unreadable"
        file["pupil/position"] = tracking.pupil
        file["pupil/area"] = tracking.pupil_area
        file["camera/position"] = tracking.camera
        for name, xy in tracking.leds.items():
            file[f"leds/{name}"] = xy
        if tracking.lamp_area is not None:
            file["lamp/area"] = tracking.lamp_area
        for item in (file["pupil/position"], file["camera/position"], *file["leds"].values()):
            item.attrs["columns"] = ["x", "y"]
            item.attrs["units"] = "px"


def load_tracking(path):
    with h5py.File(path, "r") as file:
        try:
            return Tracking(
                frame_idxs=file["frame_idxs"][:],
                pupil=file["pupil/position"][:],
                pupil_area=file["pupil/area"][:],
                camera=file["camera/position"][:],
                leds={name: item[:] for name, item in file["leds"].items()},
                status=file["status"][:],
                reference_frame=int(file.attrs["reference_frame"]),
                lamp_area=file["lamp/area"][:] if "lamp/area" in file else None,
                settings=json.loads(file.attrs["settings"]),
            )
        except KeyError as error:
            raise ValueError(f"{path} is not a tracking file: {error}") from error


def save_gaze(path, result):
    with h5py.File(path, "w") as file:
        file.attrs["software_version"] = __version__
        file.attrs["leds"] = result.leds
        file.attrs["settings"] = json.dumps(asdict(result.settings))
        file.attrs["edits"] = json.dumps([asdict(e) for e in result.edits])
        for key, value in asdict(result.calibration).items():
            file.attrs[f"calibration_{key}"] = value
        file["frame_idxs"] = result.frame_idxs
        for frame, gaze in (("eye", result.eye), ("world", result.world)):
            for name, angles in gaze.items():
                item = file.create_dataset(f"gaze_{frame}/{name}", data=angles)
                item.attrs["columns"] = ["elevation", "azimuth"]
                item.attrs["units"] = "degrees"
        file["blinks"] = result.blinks
        file["manual_blinks"] = result.manual_blinks
        file["interpolated"] = result.interpolated
        for name, rows in result.reconstructed.items():
            file[f"led_reconstructed/{name}"] = rows


def load_gaze(path):
    """Return the datasets of a gaze file as a nested dict of arrays, plus its attributes."""

    def read(group):
        return {k: read(v) if isinstance(v, h5py.Group) else np.asarray(v[()]) for k, v in group.items()}

    with h5py.File(path, "r") as file:
        return read(file), dict(file.attrs)
