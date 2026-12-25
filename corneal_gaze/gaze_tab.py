"""Tab 3: compute gaze, inspect it frame by frame and correct it by hand."""

import os

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .files import GAZE_SUFFIX, TRACKING_SUFFIX, load_tracking, save_gaze
from .geometry import load_geometry
from .processing import (
    BLINK,
    BLINK_METHODS,
    EXTRAPOLATE,
    INTERPOLATE,
    Edit,
    GazeSettings,
    apply_edit,
    compute_gaze,
    default_leds,
    update_world,
)
from .widgets import VIDEO_FILTER, FrameReader, number_field, read_number, separator, show_error

HELP = (
    "←/→ step frames.   To edit: V starts, Space marks the first and last frame, then "
    "B blink · I interpolate · E extrapolate.   Z undoes the last edit, M removes all edits."
)
EDIT_KEYS = {Qt.Key_B: BLINK, Qt.Key_I: INTERPOLATE, Qt.Key_E: EXTRAPOLATE}
EDIT_STYLE = "GazeTab { background-color: lightgreen; }"


class GazeTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("GazeTab")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setFocusPolicy(Qt.StrongFocus)
        self.reader = None
        self.tracking = None
        self.tracking_path = None
        self.geometry_data = None
        self.result = None
        self.edits = []
        self.edit_mode = False
        self.edit_frames = []

        files = QHBoxLayout()
        self.file_labels = {}
        for name, action in (
            ("Video", self.open_video),
            ("Tracking", self.open_tracking),
            ("Geometry", self.open_geometry),
        ):
            button = QPushButton(f"Load {name.lower()}")
            button.clicked.connect(action)
            self.file_labels[name] = QLabel("none")
            files.addWidget(button)
            files.addWidget(self.file_labels[name], stretch=1)

        defaults = GazeSettings()
        artifacts = QHBoxLayout()
        self.led_threshold = number_field(
            artifacts,
            "LED threshold",
            defaults.led_threshold,
            "An LED farther than this from its reference position (px) is treated as occluded",
        )
        self.led_highpass = number_field(
            artifacts,
            "LED drift filter",
            defaults.led_highpass,
            "Ignore LED movement slower than this many frames. 0 = off",
        )
        artifacts.addWidget(separator())
        self.pupil_threshold = number_field(
            artifacts,
            "Pupil change",
            defaults.pupil_threshold,
            "Fractional change in pupil area that marks a detection artefact",
        )
        self.pupil_highpass = number_field(
            artifacts,
            "Pupil drift filter",
            defaults.pupil_highpass,
            "Ignore pupil area changes slower than this many frames. 0 = off",
        )
        artifacts.addStretch(1)

        blink_row = QHBoxLayout()
        self.blink_method = QComboBox()
        self.blink_method.addItems(BLINK_METHODS)
        self.blink_method.setToolTip(
            "LEDs + pupil: displaced LEDs together with a jump in pupil area.\n"
            "Lamp: the flood-lamp reflection shrinks or disappears."
        )
        blink_row.addWidget(QLabel("Blink detection"))
        blink_row.addWidget(self.blink_method)
        self.lamp_threshold = number_field(
            blink_row,
            "Lamp threshold",
            defaults.lamp_threshold,
            "Blink if the lamp reflection is smaller than this fraction of its median area",
        )
        self.blink_gap = number_field(
            blink_row, "Blink gap-fill", defaults.blink_gap, "Merge blinks this many frames apart or closer"
        )
        self.blink_pad = number_field(blink_row, "Blink pad", defaults.blink_pad, "Frames added before each blink")
        blink_row.addWidget(separator())
        self.offset_limit = number_field(
            blink_row, "Calibration range", defaults.offset_limit, "Largest camera offset tried (px)"
        )
        blink_row.addStretch(1)

        self.process_button = QPushButton("Compute gaze")
        self.process_button.clicked.connect(self.process)
        self.status = QLabel("Load a tracking file and a geometry file.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.frame_figure = Figure(tight_layout=True)
        self.frame_canvas = FigureCanvas(self.frame_figure)
        self.frame_axis = self.frame_figure.add_subplot(111)
        self.frame_axis.set_axis_off()
        self.led_list = QListWidget()
        self.led_list.setMaximumWidth(130)
        self.led_list.setFocusPolicy(Qt.NoFocus)
        self.led_list.setToolTip("LEDs used for calibration and gaze. At least two are needed.")
        led_column = QVBoxLayout()
        led_column.addWidget(QLabel("LEDs to use"))
        led_column.addWidget(self.led_list)
        image_row = QHBoxLayout()
        image_row.addWidget(self.frame_canvas, stretch=1)
        image_row.addLayout(led_column)

        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setFocusPolicy(Qt.NoFocus)
        self.frame_slider.valueChanged.connect(self.refresh)

        plot_row = QHBoxLayout()
        self.window_field = number_field(plot_row, "Window (frames)", 200)
        self.window_field.editingFinished.connect(self.update_plots)
        self.plots = []
        plot_layout = QHBoxLayout()
        for number in (1, 2):
            combo = QComboBox()
            combo.setMinimumWidth(220)
            combo.setFocusPolicy(Qt.ClickFocus)
            combo.currentIndexChanged.connect(self.update_plots)
            plot_row.addWidget(QLabel(f"Plot {number}"))
            plot_row.addWidget(combo)
            figure = Figure(tight_layout=True)
            canvas = FigureCanvas(figure)
            canvas.setMinimumHeight(190)
            column = QVBoxLayout()
            column.addWidget(canvas, stretch=1)
            column.addWidget(NavigationToolbar(canvas, self))
            plot_layout.addLayout(column)
            self.plots.append((figure.add_subplot(111), canvas, combo))
        plot_row.addStretch(1)

        help_label = QLabel(HELP)
        help_label.setWordWrap(True)
        self.save_button = QPushButton("Save gaze")
        self.save_button.clicked.connect(self.save)

        layout = QVBoxLayout(self)
        layout.addLayout(files)
        layout.addLayout(artifacts)
        layout.addLayout(blink_row)
        layout.addWidget(self.process_button)
        layout.addWidget(self.status)
        layout.addLayout(image_row, stretch=3)
        layout.addWidget(self.frame_slider)
        layout.addLayout(plot_row)
        layout.addLayout(plot_layout, stretch=2)
        layout.addWidget(help_label)
        layout.addWidget(self.save_button)

    # Loading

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
        self.file_labels["Video"].setText(os.path.basename(path))
        self.update_image()

    def open_tracking(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open tracking file", "", "HDF5 (*.h5)")
        if path:
            self.load_tracking(path)

    def load_tracking(self, path):
        try:
            self.tracking = load_tracking(path)
        except (OSError, ValueError) as error:
            show_error(self, error)
            return
        self.tracking_path = path
        self.file_labels["Tracking"].setText(os.path.basename(path))
        self._reset_result()
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, len(self.tracking.frame_idxs) - 1)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self._fill_led_list()
        self._fill_plot_choices()
        self.refresh()

    def open_geometry(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open geometry", "", "YAML (*.yaml *.yml)")
        if path:
            self.load_geometry(path)

    def load_geometry(self, path):
        try:
            self.geometry_data = load_geometry(path)
        except Exception as error:
            show_error(self, f"Could not load the geometry: {error}")
            return
        self.file_labels["Geometry"].setText(os.path.basename(path))
        self._reset_result()
        self._fill_led_list()
        self.refresh()

    def _reset_result(self):
        self.result = None
        self.edits = []
        self._leave_edit_mode()

    def _fill_led_list(self):
        self.led_list.clear()
        if self.tracking is None:
            return
        chosen, usable = list(self.tracking.leds), set(self.tracking.leds)
        if self.geometry_data is not None:
            chosen = default_leds(self.tracking, self.geometry_data)
            usable &= set(self.geometry_data.leds)
        for name in self.tracking.leds:
            item = QListWidgetItem(name if name in usable else f"{name} (not in geometry)")
            item.setData(Qt.UserRole, name)
            item.setFlags(Qt.ItemIsUserCheckable | (Qt.ItemIsEnabled if name in usable else Qt.NoItemFlags))
            item.setCheckState(Qt.Checked if name in chosen and name in usable else Qt.Unchecked)
            self.led_list.addItem(item)

    def selected_leds(self):
        items = [self.led_list.item(i) for i in range(self.led_list.count())]
        return [item.data(Qt.UserRole) for item in items if item.checkState() == Qt.Checked]

    # Processing

    def settings(self):
        return GazeSettings(
            led_threshold=read_number(self.led_threshold, "LED threshold"),
            led_highpass=read_number(self.led_highpass, "LED drift filter", int),
            pupil_threshold=read_number(self.pupil_threshold, "Pupil change"),
            pupil_highpass=read_number(self.pupil_highpass, "Pupil drift filter", int),
            blink_method=self.blink_method.currentText(),
            lamp_threshold=read_number(self.lamp_threshold, "Lamp threshold"),
            blink_gap=read_number(self.blink_gap, "Blink gap-fill", int),
            blink_pad=read_number(self.blink_pad, "Blink pad", int),
            offset_limit=read_number(self.offset_limit, "Calibration range", int, minimum=1),
        )

    def process(self):
        if self.tracking is None or self.geometry_data is None:
            show_error(self, "Load a tracking file and a geometry file first.")
            return False
        leds = self.selected_leds()
        try:
            if len(leds) < 2:
                raise ValueError(
                    "Select at least two LEDs. LEDs can only be used if they have the same name "
                    "in the tracking and geometry files."
                )
            self.result = compute_gaze(self.tracking, self.geometry_data, leds, self.settings(), self.edits)
        except Exception as error:
            self.status.setText(f"Could not compute gaze: {error}")
            show_error(self, error)
            return False
        self._show_summary()
        self._fill_plot_choices()
        self.refresh()
        return True

    def _show_summary(self):
        c = self.result.calibration
        text = (
            f"Camera offset ({c.offset[0]:.2f}, {c.offset[1]:.2f}) px from {c.n_frames} frames. "
            f"Mean disagreement between LEDs: elevation {c.initial_elevation_disagreement:.2f}° → "
            f"{c.elevation_disagreement:.2f}°, azimuth {c.initial_azimuth_disagreement:.2f}° → "
            f"{c.azimuth_disagreement:.2f}°. Blinks: {int(self.result.blinks.sum())} of "
            f"{len(self.result.blinks)} frames. Manual edits: {len(self.edits)}."
        )
        if c.at_search_limit:
            text += "  WARNING: the offset is at the edge of the search range. Check the geometry or widen the range."
        self.status.setText(text)

    def save(self):
        if self.result is None:
            show_error(self, "Compute gaze first.")
            return
        stem = self.tracking_path
        stem = stem[: -len(TRACKING_SUFFIX)] if stem.endswith(TRACKING_SUFFIX) else os.path.splitext(stem)[0]
        path, _ = QFileDialog.getSaveFileName(self, "Save gaze", stem + GAZE_SUFFIX, "HDF5 (*.h5)")
        if not path:
            return
        if not path.endswith(".h5"):
            path += ".h5"
        if os.path.exists(path) and os.path.samefile(path, self.tracking_path):
            show_error(self, "Choose a different name: this would overwrite the tracking file.")
            return
        save_gaze(path, self.result)
        self.status.setText(f"Saved gaze to {path}")

    # Display

    @property
    def row(self):
        return self.frame_slider.value()

    def refresh(self):
        self.update_image()
        self.update_plots()

    def update_image(self):
        ax = self.frame_axis
        ax.clear()
        ax.set_axis_off()
        frame_number = self.row if self.tracking is None else int(self.tracking.frame_idxs[self.row])
        title = f"Frame {frame_number}"
        if self.reader is not None:
            frame = self.reader.read(frame_number)
            if frame is not None:
                ax.imshow(frame)
        if self.tracking is not None:
            ax.plot(*self.tracking.pupil[self.row], "ro", markersize=8, label="pupil")
            ax.plot(*self.tracking.camera[self.row], "co", markersize=5, label="camera LED")
            for i, xy in enumerate(self.tracking.leds.values()):
                ax.plot(*xy[self.row], "bo", markersize=5, label="LEDs" if i == 0 else None)
            if self.result is not None:
                ax.plot(*self.result.pupil[self.row], "g+", markersize=10, label="pupil used")
                for i, xy in enumerate(self.result.led_positions.values()):
                    ax.plot(*xy[self.row], "gx", markersize=8, label="LEDs used" if i == 0 else None)
                if self.result.blinks[self.row]:
                    title += " (blink)"
            if self.reader is not None:
                ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
        ax.set_title(title)
        self.frame_canvas.draw_idle()

    def _plot_data(self):
        """All plottable traces as {name: (values, y label, threshold or None)}."""
        if self.tracking is None:
            return {}
        t, r = self.tracking, self.result
        traces = {}
        if r is not None:
            for frame, gaze in (("eye", r.eye), ("world", r.world)):
                for name in ["mean", *r.leds]:
                    for i, axis in enumerate(("elevation", "azimuth")):
                        traces[f"{name} {axis} ({frame})"] = (gaze[name][:, i], "deg", None)
            traces["Blinks"] = (r.blinks.astype(float), "1 = blink", None)
            traces["Pupil change"] = (r.pupil_change, "fraction", r.settings.pupil_threshold)
            for name in r.leds:
                traces[f"{name} displacement"] = (r.led_displacement[name], "px", r.settings.led_threshold)
        traces["Pupil x"], traces["Pupil y"] = ((t.pupil[:, i], "px", None) for i in (0, 1))
        traces["Pupil area"] = (t.pupil_area, "px²", None)
        if t.lamp_area is not None:
            lit = t.lamp_area[t.lamp_area > 0]
            limit = r.settings.lamp_threshold * np.median(lit) if r is not None and len(lit) else None
            traces["Lamp area"] = (t.lamp_area, "px²", limit)
        for name, xy in t.leds.items():
            traces[f"{name} x"], traces[f"{name} y"] = ((xy[:, i], "px", None) for i in (0, 1))
        if r is not None:
            traces["Pupil x (used)"], traces["Pupil y (used)"] = ((r.pupil[:, i], "px", None) for i in (0, 1))
            for name, xy in r.led_positions.items():
                traces[f"{name} x (used)"] = (xy[:, 0], "px", None)
                traces[f"{name} y (used)"] = (xy[:, 1], "px", None)
        return traces

    def _fill_plot_choices(self):
        names = list(self._plot_data())
        for index, (_, _, combo) in enumerate(self.plots):
            current = combo.currentText()
            # Show gaze as soon as it is available unless the user chose another trace.
            keep = current in names and not (self.result is not None and current in ("Pupil x", "Pupil y"))
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            combo.setCurrentIndex(names.index(current) if keep else index)
            combo.blockSignals(False)

    def update_plots(self):
        traces = self._plot_data()
        try:
            half = max(1, read_number(self.window_field, "Window", int) // 2)
        except ValueError:
            half = 100
        for ax, canvas, combo in self.plots:
            ax.clear()
            name = combo.currentText()
            if name in traces:
                values, label, threshold = traces[name]
                rows = np.arange(max(0, self.row - half), min(len(values), self.row + half + 1))
                numbers = self.tracking.frame_idxs
                ax.plot(numbers[rows], values[rows], "k-", linewidth=1)
                ax.axvline(numbers[self.row], color="g", linestyle="--")
                for edge in self.edit_frames:
                    ax.axvline(numbers[edge], color="r", linestyle="--")
                if threshold is not None:
                    ax.axhline(threshold, color="r", linewidth=0.8)
                finite = values[np.isfinite(values)]
                if len(finite) and np.ptp(finite) > 0:
                    margin = np.ptp(finite) * 0.1
                    ax.set_ylim(finite.min() - margin, finite.max() + margin)
                ax.set_xlabel("Frame")
                ax.set_ylabel(label)
                ax.set_title(name, fontsize=9)
            canvas.draw_idle()

    # Manual edits

    def _enter_edit_mode(self):
        if self.result is None:
            self.status.setText("Compute gaze before editing.")
            return
        self.edit_mode = True
        self.edit_frames = []
        self.setStyleSheet(EDIT_STYLE)
        self.status.setText("Editing: move to the first frame and press Space, then to the last frame and press Space.")
        self.update_plots()

    def _leave_edit_mode(self):
        self.edit_mode = False
        self.edit_frames = []
        self.setStyleSheet("")

    def _apply_edit(self, kind):
        if not self.edit_mode or len(self.edit_frames) < 2:
            self.status.setText("Press V, then mark the first and last frame with Space.")
            return
        edit = Edit(kind, *sorted(self.edit_frames))
        try:
            apply_edit(self.result, edit)
        except ValueError as error:
            self.status.setText(str(error))
            return
        update_world(self.result, self.geometry_data)
        self.edits.append(edit)
        self._leave_edit_mode()
        first, last = self.tracking.frame_idxs[[edit.start, edit.stop]]
        self.status.setText(f"Applied: {kind}, frames {first}-{last}. Press Z to undo.")
        self.refresh()

    def _replace_edits(self, edits, message):
        previous, self.edits = self.edits, edits
        self._leave_edit_mode()
        if self.process():
            self.status.setText(message)
        else:
            self.edits = previous

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key_Right, Qt.Key_Left):
            self.frame_slider.setValue(self.row + (1 if key == Qt.Key_Right else -1))
        elif key == Qt.Key_V:
            self._enter_edit_mode()
        elif key == Qt.Key_Escape and self.edit_mode:
            self._leave_edit_mode()
            self.update_plots()
        elif key == Qt.Key_Space and self.edit_mode:
            self.edit_frames = (self.edit_frames + [self.row])[-2:]
            self.update_plots()
        elif key in EDIT_KEYS:
            self._apply_edit(EDIT_KEYS[key])
        elif key == Qt.Key_Z and self.edits:
            self._replace_edits(self.edits[:-1], "Undid the last edit.")
        elif key == Qt.Key_M and self.edits:
            self._replace_edits([], "Removed all manual edits.")
        else:
            super().keyPressEvent(event)
