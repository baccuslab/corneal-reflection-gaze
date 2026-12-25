"""Tab 2: enter, view and save the 3-D positions of the eye, camera and LEDs."""

import numpy as np
import yaml
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .geometry import ROLES, GeometryError, apparent_midpoint, parse_points
from .widgets import read_number, show_error

COLORS = {"E": "black", "C": "cyan", "F": "red", None: "blue"}
ROLE_KEYS = {Qt.Key_E: "E", Qt.Key_C: "C", Qt.Key_F: "F"}
HELP = (
    "Add the eye, the camera and every LED, in any one length unit: x lateral, y depth, z up. "
    "Select a point and press E (eye), C (camera) or F (fiducial LED) to change its role, or Delete to remove it."
)


class PointDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add point")
        form = QFormLayout(self)
        self.label = QLineEdit()
        self.label.setPlaceholderText("e.g. eye, camera, se")
        self.role = QComboBox()
        for tag, name in ROLES.items():
            self.role.addItem(name, tag)
        self.coordinates = {axis: QLineEdit() for axis in "xyz"}
        form.addRow("Label", self.label)
        form.addRow("Role", self.role)
        for axis, field in self.coordinates.items():
            form.addRow(axis, field)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def point(self):
        label = self.label.text().strip()
        if not label:
            raise ValueError("Give the point a label.")
        xyz = {axis: read_number(field, axis, minimum=-np.inf) for axis, field in self.coordinates.items()}
        return {"label": label, "coordinates": xyz, "tag": self.role.currentData()}


class GeometryTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.points = []

        buttons = QHBoxLayout()
        for text, action in (
            ("Add point", self.add_point),
            ("Load geometry", self.open_geometry),
            ("Save geometry", self.save_geometry),
        ):
            button = QPushButton(text)
            button.clicked.connect(action)
            buttons.addWidget(button)
        help_label = QLabel(HELP)
        help_label.setWordWrap(True)

        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        self.axis = self.figure.add_subplot(111, projection="3d")
        self.point_list = QListWidget()
        self.point_list.setMaximumHeight(170)
        self.point_list.keyPressEvent = self._list_key
        self.status = QLabel()
        self.status.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(help_label)
        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(self.point_list)
        layout.addWidget(self.status)
        self.refresh()

    def add_point(self):
        dialog = PointDialog(self)
        if dialog.exec_() != QDialog.Accepted:
            return
        try:
            point = dialog.point()
        except ValueError as error:
            show_error(self, error)
            return
        self.points = [p for p in self.points if p["label"] != point["label"]] + [point]
        self.refresh()

    def _list_key(self, event):
        row = self.point_list.currentRow()
        if 0 <= row < len(self.points):
            if event.key() in ROLE_KEYS:
                self.points[row]["tag"] = ROLE_KEYS[event.key()]
            elif event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
                del self.points[row]
            else:
                QListWidget.keyPressEvent(self.point_list, event)
                return
            self.refresh()
            self.point_list.setCurrentRow(min(row, len(self.points) - 1))
        else:
            QListWidget.keyPressEvent(self.point_list, event)

    def refresh(self):
        self.point_list.clear()
        for p in self.points:
            xyz = ", ".join(f"{p['coordinates'][axis]:g}" for axis in "xyz")
            self.point_list.addItem(f"{p['label']} [{ROLES.get(p['tag'], 'no role')}]: ({xyz})")
        self._report()
        self._draw()

    def _report(self):
        try:
            geometry = parse_points(self.points)
        except GeometryError as error:
            self.status.setText(f"Not complete yet: {error}" if self.points else "")
            return
        angles = []
        for name, angle in geometry.led_angles.items():
            el, az = np.degrees(apparent_midpoint(angle))
            angles.append(f"{name} ({el:.1f}°, {az:.1f}°)")
        self.status.setText(
            "Expected direction of each LED reflection from the camera axis (elevation, azimuth): " + ", ".join(angles)
        )

    def _draw(self):
        ax = self.axis
        ax.clear()
        xyz = np.array([[p["coordinates"][a] for a in "xyz"] for p in self.points]).reshape(-1, 3)
        for p, position in zip(self.points, xyz):
            ax.scatter(*position, color=COLORS.get(p["tag"], "blue"), depthshade=False)
            ax.text(*position, f" {p['label']}")
        eye = [position for p, position in zip(self.points, xyz) if p["tag"] == "E"]
        if eye:
            for p, position in zip(self.points, xyz):
                if p["tag"] in ("C", "F"):
                    ax.plot(*np.array([eye[0], position]).T, color=COLORS[p["tag"]], alpha=0.3, linewidth=1)
        ax.set_xlabel("x (lateral)")
        ax.set_ylabel("y (depth)")
        ax.set_zlabel("z (up)")
        if len(xyz):
            center = (xyz.max(axis=0) + xyz.min(axis=0)) / 2
            half = max(np.ptp(xyz, axis=0).max() / 2, 1) * 1.1
            for set_limits, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
                set_limits(c - half, c + half)
        ax.set_box_aspect((1, 1, 1))
        self.canvas.draw_idle()

    def save_geometry(self):
        try:
            parse_points(self.points)
        except GeometryError as error:
            show_error(self, error)
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save geometry", "", "YAML (*.yaml)")
        if not path:
            return
        if not path.endswith((".yaml", ".yml")):
            path += ".yaml"
        with open(path, "w") as file:
            yaml.safe_dump(self.points, file, sort_keys=False)

    def open_geometry(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load geometry", "", "YAML (*.yaml *.yml)")
        if path:
            self.load_geometry(path)

    def load_geometry(self, path):
        try:
            with open(path) as file:
                points = yaml.safe_load(file)
            parse_points(points)
        except (OSError, yaml.YAMLError, GeometryError) as error:
            show_error(self, f"Could not load the geometry: {error}")
            return
        self.points = [
            {
                "label": str(p["label"]),
                "coordinates": {a: float(p["coordinates"][a]) for a in "xyz"},
                "tag": p.get("tag"),
            }
            for p in points
        ]
        self.refresh()
