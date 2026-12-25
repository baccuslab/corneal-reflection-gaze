"""Small helpers shared by the tabs."""

import cv2
from PyQt5.QtWidgets import QFrame, QLabel, QLineEdit, QMessageBox

VIDEO_FILTER = "Videos (*.mp4 *.avi *.mov *.mkv)"


def show_error(parent, message):
    QMessageBox.warning(parent, "Corneal reflection gaze estimation", str(message))


def separator(shape=QFrame.VLine):
    line = QFrame()
    line.setFrameShape(shape)
    line.setFrameShadow(QFrame.Sunken)
    return line


def number_field(layout, label, value, tooltip="", width=55):
    """Add a labelled text field to a layout and return the field."""
    text = QLabel(label)
    field = QLineEdit(f"{value:g}")
    field.setMaximumWidth(width)
    text.setToolTip(tooltip)
    field.setToolTip(tooltip)
    layout.addWidget(text)
    layout.addWidget(field)
    return field


def read_number(field, name, kind=float, minimum=0):
    try:
        value = kind(float(field.text()))
    except ValueError:
        raise ValueError(f"'{name}' must be a number, not '{field.text()}'.") from None
    if value < minimum:
        raise ValueError(f"'{name}' must be at least {minimum}.")
    return value


class FrameReader:
    """Random access to video frames, avoiding seeks when stepping forward."""

    def __init__(self, path):
        self.video = cv2.VideoCapture(str(path))
        self.count = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT)) if self.video.isOpened() else 0
        if self.count < 1:
            raise OSError(f"Could not read a video from {path}")
        self._next = 0

    def read(self, index):
        """Return the frame as an RGB image, or None if it cannot be decoded."""
        if index != self._next:
            self.video.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.video.read()
        self._next = index + 1 if ok else -1
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None
