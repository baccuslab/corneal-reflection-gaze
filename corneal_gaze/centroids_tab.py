"""Tab 1: mark the pupil and corneal reflections, tune detection, track the video."""

import os
import shutil
import subprocess

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressDialog,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .detection import (
    DoGParameters,
    Marks,
    default_led_parameters,
    default_pupil_parameters,
    default_workers,
    filter_frame,
    to_gray,
    track_video,
)
from .files import TRACKING_SUFFIX, save_tracking
from .widgets import VIDEO_FILTER, FrameReader, number_field, read_number, show_error

VIEWS = ("Raw", "Pupil DoG", "Pupil threshold", "LED DoG", "LED threshold")
HELP = (
    "Click a point, then press:  P pupil · C camera LED · F fiducial LED · L / R crop corners.   "
    "To remove one mark, click it in the image or the list and press Delete. Esc clears all marks.   "
    "Views: 1 raw, 2-3 pupil, 4-5 LEDs.   ←/→ 1 frame, J/K 5 frames."
)
SELECT_DISTANCE = 12  # screen pixels within which a click selects an existing mark
PARAMETERS = (
    ("power", "power", "Exponent applied to the image before filtering"),
    ("small_sigma", "small gauss", "Sigma of the narrow Gaussian (px)"),
    ("large_sigma", "large gauss", "Sigma of the wide Gaussian (px)"),
    ("threshold", "threshold", "Threshold on the filtered image (0-255)"),
    ("min_area", "min area", "Ignore smaller blobs (px²). 0 = off"),
    ("max_distance", "max distance", "Ignore blobs farther than this from the mark (px). 0 = off"),
)


class CentroidsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.reader = None
        self.video_path = None
        self.current_frame = 0
        self.view = 0
        self.clicked = None
        self.crop_corners = {}
        self._clear_marks()

        self.open_button = QPushButton("Load video")
        self.open_button.clicked.connect(self.open_video)
        self.crop_button = QPushButton("Crop")
        self.crop_button.setToolTip("Save a cropped copy of the video between the corners set with L and R")
        self.crop_button.clicked.connect(self.crop_video)
        top = QHBoxLayout()
        top.addWidget(self.open_button)
        top.addWidget(self.crop_button)

        self.pupil_fields, pupil_row = self._parameter_row("Pupil", default_pupil_parameters())
        self.led_fields, led_row = self._parameter_row("LED", default_led_parameters())

        self.figure = Figure(tight_layout=True)
        self.axis = self.figure.add_subplot(111)
        self.axis.set_axis_off()
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect("button_press_event", self._clicked)
        self.low_slider, self.high_slider = QSlider(Qt.Vertical), QSlider(Qt.Vertical)
        for slider, value in ((self.low_slider, 0), (self.high_slider, 255)):
            slider.setRange(0, 255)
            slider.setValue(value)
            slider.setToolTip("Display contrast (does not affect detection)")
            slider.valueChanged.connect(self.update_frame)
        self.mark_list = QListWidget()
        self.mark_list.setFixedWidth(230)
        self.mark_list.setFocusPolicy(Qt.NoFocus)
        self.mark_list.itemSelectionChanged.connect(self._selection_changed)
        self.mark_list.itemClicked.connect(lambda item: self.setFocus())  # so that Delete reaches this tab
        self.remove_button = QPushButton("Remove mark")
        self.remove_button.setToolTip("Remove the selected mark (Delete)")
        self.remove_button.setFocusPolicy(Qt.NoFocus)
        self.remove_button.clicked.connect(self.remove_selected)
        mark_column = QVBoxLayout()
        mark_column.addWidget(self.mark_list, stretch=1)
        mark_column.addWidget(self.remove_button)
        middle = QHBoxLayout()
        middle.addWidget(self.canvas, stretch=1)
        middle.addWidget(self.low_slider)
        middle.addWidget(self.high_slider)
        middle.addLayout(mark_column)

        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setFocusPolicy(Qt.NoFocus)
        self.frame_slider.valueChanged.connect(self.go_to_frame)
        self.frame_field = QLineEdit("0")
        self.frame_field.setMaximumWidth(80)
        self.frame_field.returnPressed.connect(self._frame_entered)
        navigation = QHBoxLayout()
        navigation.addWidget(self.frame_slider, stretch=1)
        navigation.addWidget(self.frame_field)

        section = QHBoxLayout()
        self.first_field = number_field(section, "First frame", 0, width=80)
        self.last_field = number_field(section, "Last frame", 100, "Included in the tracked section", 80)
        self.all_frames = QCheckBox("All frames")
        self.all_frames.toggled.connect(self._all_frames_toggled)
        section.addWidget(self.all_frames)
        self.workers_field = number_field(
            section, "Parallel processes", default_workers(), "More is faster, up to your number of CPU cores"
        )
        section.addStretch(1)
        self.track_button = QPushButton("Track section")
        self.track_button.clicked.connect(self.track)

        self.status = QLabel("Load a video to begin.")
        help_label = QLabel(HELP)
        help_label.setWordWrap(True)

        layout = QVBoxLayout(self)
        for item in (top, pupil_row, led_row):
            layout.addLayout(item)
        layout.addWidget(help_label)
        layout.addLayout(middle, stretch=1)
        layout.addLayout(navigation)
        layout.addLayout(section)
        layout.addWidget(self.track_button)
        layout.addWidget(self.status)
        self._update_marks()

    def _parameter_row(self, title, defaults):
        row = QHBoxLayout()
        fields = {}
        for key, label, tooltip in PARAMETERS:
            fields[key] = number_field(row, f"{title} {label}", getattr(defaults, key), tooltip)
            fields[key].editingFinished.connect(self.update_frame)
        row.addStretch(1)
        return fields, row

    def parameters(self):
        """Current (pupil, LED) detection settings."""
        rows = []
        for title, fields in (("Pupil", self.pupil_fields), ("LED", self.led_fields)):
            values = {k: read_number(fields[k], f"{title} {label}") for k, label, _ in PARAMETERS}
            if values["large_sigma"] <= values["small_sigma"]:
                raise ValueError(f"{title}: the large Gaussian must be wider than the small one.")
            rows.append(DoGParameters(**values))
        return rows

    # Video and navigation

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open video", "", VIDEO_FILTER)
        if path:
            self.load_video(path)

    def load_video(self, path):
        try:
            self.reader = FrameReader(path)
        except OSError as error:
            show_error(self, error)
            return
        self.video_path = path
        self.crop_corners = {}
        self._clear_marks()
        self.current_frame = 0
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, self.reader.count - 1)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self._all_frames_toggled(self.all_frames.isChecked())
        self.status.setText(f"{os.path.basename(path)}: {self.reader.count} frames")
        self._update_marks()
        self.update_frame()

    def go_to_frame(self, index):
        if self.reader is None:
            return
        self.current_frame = max(0, min(int(index), self.reader.count - 1))
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(self.current_frame)
        self.frame_slider.blockSignals(False)
        self.update_frame()

    def _frame_entered(self):
        try:
            self.go_to_frame(read_number(self.frame_field, "Frame", int))
        except ValueError as error:
            self.status.setText(str(error))
        self.setFocus()

    def _all_frames_toggled(self, checked):
        if checked and self.reader is not None:
            self.first_field.setText("0")
            self.last_field.setText(str(self.reader.count - 1))

    def update_frame(self):
        if self.reader is None:
            return
        self.frame_field.setText(str(self.current_frame))
        frame = self.reader.read(self.current_frame)
        self.axis.clear()
        self.axis.set_axis_off()
        if frame is None:
            self.status.setText(f"Frame {self.current_frame} could not be read.")
            self.canvas.draw_idle()
            return
        image = to_gray(frame)
        if self.view:
            try:
                image = filter_frame(frame, *self.parameters())[self.view - 1]
            except ValueError as error:
                self.status.setText(str(error))
        low, high = self.low_slider.value(), self.high_slider.value()
        self.axis.imshow(image, "gray", clim=(low, max(high, low + 1)))
        self.axis.set_title(f"{VIEWS[self.view]}, frame {self.current_frame}")
        points = [("pupil", self.pupil, "r"), ("camera", self.camera, "c")]
        points += [(name, xy, "b") for name, xy in self.leds.items()]
        for name, xy, color in points:
            if xy is not None:
                self.axis.plot(*xy, "o", color=color, alpha=0.7)
                self.axis.annotate(name, xy, (6, 6), textcoords="offset points", color="yellow")
        if self.clicked is not None:
            self.axis.plot(*self.clicked, "+", color="lime", markersize=12)
        selected = self._mark_positions().get(self._selected())
        if selected is not None:
            self.axis.plot(*selected, "o", color="lime", markersize=14, fillstyle="none", markeredgewidth=2)
        for x, y in self.crop_corners.values():
            self.axis.axvline(x, color="r")
            self.axis.axhline(y, color="r")
        self.canvas.draw_idle()

    # Marks

    def _clear_marks(self):
        self.pupil = None
        self.camera = None
        self.leds = {}
        self.reference_frame = None
        self.clicked = None

    def _clicked(self, event):
        self.setFocus()
        if event.inaxes is self.axis and event.xdata is not None and self.reader is not None:
            self.clicked = (float(event.xdata), float(event.ydata))
            self._select(self._mark_near(event.x, event.y))
            self.update_frame()

    def _mark(self, kind):
        """Record the last click as the pupil, camera LED or a fiducial LED."""
        if self.clicked is None:
            self.status.setText("Click a point in the image first.")
            return
        if self.reference_frame not in (None, self.current_frame):
            self.status.setText(
                f"All marks must be on the same frame. Go back to frame {self.reference_frame}, "
                "or press Esc to start again."
            )
            return
        if kind == "led":
            name, ok = QInputDialog.getText(
                self, "Fiducial LED", "LED name (must be the same as in the geometry file, e.g. se):"
            )
            name = name.strip()
            if not ok or not name:
                return
            if "/" in name or name == "mean":
                self.status.setText(f"'{name}' cannot be used as an LED name.")
                return
            self.leds[name] = self.clicked
        else:
            setattr(self, kind, self.clicked)
        self.reference_frame = self.current_frame
        self.clicked = None
        self._update_marks()
        self.update_frame()

    def _mark_positions(self):
        """Position of every existing mark, keyed by (kind, name)."""
        positions = {("pupil", None): self.pupil, ("camera", None): self.camera}
        positions.update({("led", name): xy for name, xy in self.leds.items()})
        positions.update({("crop", corner): xy for corner, xy in self.crop_corners.items()})
        return {key: xy for key, xy in positions.items() if xy is not None}

    def _mark_near(self, x, y):
        """The mark closest to a position on the canvas, or None if none is within reach."""
        distances = {}
        for key, xy in self._mark_positions().items():
            mark_x, mark_y = self.axis.transData.transform(xy)
            distances[key] = ((mark_x - x) ** 2 + (mark_y - y) ** 2) ** 0.5
        nearest = min(distances, key=distances.get, default=None)
        return nearest if nearest is not None and distances[nearest] <= SELECT_DISTANCE else None

    def _selected(self):
        items = self.mark_list.selectedItems()
        return items[0].data(Qt.UserRole) if items else None

    def _select(self, key):
        """Select a mark in the list; None clears the selection."""
        self.mark_list.blockSignals(True)
        self.mark_list.clearSelection()
        for row in range(self.mark_list.count()):
            item = self.mark_list.item(row)
            if key is not None and item.data(Qt.UserRole) == key:
                item.setSelected(True)
        self.mark_list.blockSignals(False)
        self.remove_button.setEnabled(self._selected() is not None)

    def _selection_changed(self):
        self.remove_button.setEnabled(self._selected() is not None)
        self.update_frame()

    def remove_selected(self):
        """Remove the selected mark and leave the others in place."""
        key = self._selected()
        if key is None:
            self.status.setText("Click a mark in the image or the list first.")
            return
        kind, name = key
        if kind == "led":
            del self.leds[name]
        elif kind == "crop":
            del self.crop_corners[name]
        else:
            setattr(self, kind, None)
        if self.pupil is None and self.camera is None and not self.leds:
            self.reference_frame = None  # nothing left, so any frame can be marked next
        label = {"pupil": "the pupil mark", "camera": "the camera LED mark"}.get(kind)
        self.status.setText(f"Removed {label or (f'LED {name}' if kind == 'led' else f'the {name} crop corner')}.")
        self._update_marks()
        self.update_frame()

    def _update_marks(self):
        self.mark_list.blockSignals(True)
        self.mark_list.clear()

        def add(text, key=None):
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, key)
            if key is None:
                item.setFlags(Qt.ItemIsEnabled)  # information only, cannot be selected
            self.mark_list.addItem(item)

        add(f"Reference frame: {'none yet' if self.reference_frame is None else self.reference_frame}")
        titles = {"pupil": "Pupil (P)", "camera": "Camera LED (C)"}
        positions = self._mark_positions()
        for kind, title in titles.items():
            if (kind, None) not in positions:
                add(f"{title}: not marked")
        for (kind, name), (x, y) in positions.items():
            title = titles.get(kind) or (f"LED {name} (F)" if kind == "led" else f"Crop {name}")
            add(f"{title}: ({x:.0f}, {y:.0f})", (kind, name))
        if len(self.leds) < 2:
            add("Mark at least 2 LEDs (F)")
        self.mark_list.blockSignals(False)
        self.remove_button.setEnabled(False)

    def keyPressEvent(self, event):
        key = event.key()
        if Qt.Key_1 <= key <= Qt.Key_5:
            self.view = key - Qt.Key_1
            self.update_frame()
        elif key == Qt.Key_P:
            self._mark("pupil")
        elif key == Qt.Key_C:
            self._mark("camera")
        elif key == Qt.Key_F:
            self._mark("led")
        elif key in (Qt.Key_L, Qt.Key_R):
            if self.clicked is None:
                self.status.setText("Click a point in the image first.")
                return
            self.crop_corners["upper left" if key == Qt.Key_L else "lower right"] = self.clicked
            self.clicked = None
            self._update_marks()
            self.update_frame()
        elif key in (Qt.Key_Delete, Qt.Key_Backspace):
            self.remove_selected()
        elif key == Qt.Key_Escape:
            self._clear_marks()
            self.crop_corners = {}
            self._update_marks()
            self.update_frame()
        elif key in (Qt.Key_Right, Qt.Key_Left, Qt.Key_K, Qt.Key_J):
            step = {Qt.Key_Right: 1, Qt.Key_Left: -1, Qt.Key_K: 5, Qt.Key_J: -5}[key]
            self.go_to_frame(self.current_frame + step)
        else:
            super().keyPressEvent(event)

    # Cropping and tracking

    def crop_video(self):
        if len(self.crop_corners) < 2:
            show_error(self, "Click the upper-left corner and press L, then the lower-right corner and press R.")
            return
        if shutil.which("ffmpeg") is None:
            show_error(self, "Cropping needs ffmpeg, which was not found. See the README for how to install it.")
            return
        (x0, y0), (x1, y1) = (self.crop_corners[k] for k in ("upper left", "lower right"))
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        width, height = (int(x1) - x0) // 2 * 2, (int(y1) - y0) // 2 * 2  # H.264 needs even sizes
        if width < 2 or height < 2:
            show_error(self, "The lower-right corner must be below and to the right of the upper-left corner.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save cropped video", "", "MP4 video (*.mp4)")
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"
        if os.path.exists(path) and os.path.samefile(path, self.video_path):
            show_error(self, "Choose a different name: this would overwrite the original video.")
            return
        command = ["ffmpeg", "-y", "-loglevel", "error", "-i", self.video_path, "-an"]
        command += ["-filter:v", f"crop={width}:{height}:{x0}:{y0}", "-c:v", "libx264", "-crf", "10", path]
        self.status.setText("Cropping…")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            run = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        finally:
            QApplication.restoreOverrideCursor()
        if run.returncode:
            show_error(self, f"ffmpeg could not crop the video:\n{run.stderr[-1000:]}")
            return
        self.load_video(path)
        self.status.setText(f"Saved and loaded {path}")

    def marks(self):
        missing = [n for n, xy in (("the pupil (P)", self.pupil), ("the camera LED (C)", self.camera)) if xy is None]
        if len(self.leds) < 2:
            missing.append("at least two fiducial LEDs (F)")
        if missing:
            raise ValueError("Mark " + ", ".join(missing) + " before tracking.")
        return Marks(self.pupil, self.camera, dict(self.leds), self.reference_frame)

    def track(self):
        if self.reader is None:
            show_error(self, "Load a video first.")
            return
        try:
            marks = self.marks()
            pupil_parameters, led_parameters = self.parameters()
            first = read_number(self.first_field, "First frame", int)
            last = read_number(self.last_field, "Last frame", int)
            workers = read_number(self.workers_field, "Parallel processes", int, minimum=1)
        except ValueError as error:
            show_error(self, error)
            return
        suggestion = os.path.splitext(self.video_path)[0] + TRACKING_SUFFIX
        path, _ = QFileDialog.getSaveFileName(self, "Save tracking", suggestion, "HDF5 (*.h5)")
        if not path:
            return
        if not path.endswith(".h5"):
            path += ".h5"

        dialog = QProgressDialog("Tracking…", "Cancel", 0, 100, self)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)

        def progress(done, total):
            dialog.setMaximum(total)
            dialog.setValue(done)
            QApplication.processEvents()
            return not dialog.wasCanceled()

        try:
            tracking = track_video(
                self.video_path, marks, pupil_parameters, led_parameters, first, last, workers, progress
            )
            if tracking is not None:
                save_tracking(path, tracking)
        except Exception as error:
            show_error(self, f"Tracking failed: {error}")
            return
        finally:
            dialog.close()
        if tracking is None:
            self.status.setText("Tracking cancelled. Nothing was saved.")
            return
        lost = int((tracking.status != 0).sum())
        self.status.setText(f"Saved {len(tracking.frame_idxs)} frames to {path} ({lost} with a missing pupil or LED)")
