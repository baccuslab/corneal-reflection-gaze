"""End-to-end checks: video -> tracking file -> gaze file, through the API and the GUI."""

import numpy as np
import pytest
import yaml
from synthetic import CAMERA_LED_OFFSET, GEOMETRY, POINTS, make_video

from corneal_gaze.detection import DoGParameters, filter_frame, track_video
from corneal_gaze.files import load_gaze, load_tracking, save_tracking
from corneal_gaze.processing import compute_gaze

PUPIL = DoGParameters(power=2, small_sigma=8, large_sigma=40, threshold=170, max_distance=90)
LED = DoGParameters(power=1, small_sigma=1, large_sigma=6, threshold=110, max_distance=30)
BLINKS = range(30, 34)


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "eye.avi"
    marks, truth = make_video(path, n=60, blinks=BLINKS)
    return path, marks, truth


def test_tracking_to_gaze(recording, tmp_path):
    path, marks, truth = recording
    tracking = track_video(path, marks, PUPIL, LED, workers=2)
    assert len(tracking.frame_idxs) == 60
    assert tracking.status.nonzero()[0].tolist() == list(BLINKS)
    save_tracking(tmp_path / "t.h5", tracking)
    loaded = load_tracking(tmp_path / "t.h5")
    np.testing.assert_array_equal(loaded.pupil, tracking.pupil)
    result = compute_gaze(loaded, GEOMETRY)
    assert result.blinks[30:34].all()
    np.testing.assert_allclose(result.calibration.offset, -CAMERA_LED_OFFSET, atol=0.5)
    assert np.nanmax(np.abs(result.eye["mean"] - truth)) < 0.7


def test_sections_limits_and_cancelling(recording):
    path, marks, _ = recording
    marks.reference_frame = 52
    section = track_video(path, marks, PUPIL, LED, 50, 55, workers=1)
    assert section.frame_idxs.tolist() == list(range(50, 56))
    assert section.reference_index == 2
    assert len(track_video(path, marks, PUPIL, LED, 50, 5000, workers=1).frame_idxs) == 10
    with pytest.raises(ValueError, match="reference frame"):
        track_video(path, marks, PUPIL, LED, 0, 30, workers=1)
    assert track_video(path, marks, PUPIL, LED, workers=1, progress=lambda done, total: False) is None
    strict = DoGParameters(1, 1, 6, 110, min_area=1e6)
    assert np.isnan(track_video(path, marks, PUPIL, strict, 50, 53, workers=1).leds["se"]).all()
    marks.reference_frame = 0


def test_featureless_frame_gives_no_blobs():
    images = filter_frame(np.full((40, 50, 3), 7, np.uint8), PUPIL, LED)
    assert not any(image.any() for image in images)


def test_gui_workflow(recording, tmp_path, monkeypatch):
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QKeyEvent
    from PyQt5.QtWidgets import QApplication, QFileDialog, QInputDialog

    from corneal_gaze import centroids_tab, gaze_tab, geometry_tab
    from corneal_gaze.app import create_window

    path, marks, truth = recording
    app = QApplication.instance() or QApplication([])
    errors = []
    for module in (centroids_tab, gaze_tab, geometry_tab):
        monkeypatch.setattr(module, "show_error", lambda parent, message: errors.append(str(message)))

    def press(widget, key):
        widget.keyPressEvent(QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier))

    def answer(name, value):
        monkeypatch.setattr(QFileDialog, name, staticmethod(lambda *a, **k: (str(value), "")))

    window = create_window()
    window.show()
    centroids, geometry, gaze = window.centroids_tab, window.geometry_tab, window.gaze_tab

    # Nothing may fail before anything is loaded.
    for key in (Qt.Key_P, Qt.Key_F, Qt.Key_Right, Qt.Key_L, Qt.Key_2):
        press(centroids, key)
    for key in (Qt.Key_V, Qt.Key_Space, Qt.Key_I, Qt.Key_Z, Qt.Key_M):
        press(gaze, key)
    centroids.track()
    gaze.process()
    gaze.save()
    assert len(errors) == 3
    errors.clear()

    centroids.load_video(str(path))
    centroids.all_frames.setChecked(True)
    assert centroids.last_field.text() == "59"
    for fields, values in ((centroids.pupil_fields, PUPIL), (centroids.led_fields, LED)):
        for name, field in fields.items():
            field.setText(str(getattr(values, name)))
    for key, xy in ((Qt.Key_P, marks.pupil), (Qt.Key_C, marks.camera)):
        centroids.clicked = xy
        press(centroids, key)
    for name, xy in marks.leds.items():
        monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, name=name, **k: (name, True)))
        centroids.clicked = xy
        press(centroids, Qt.Key_F)
    for key in (Qt.Key_2, Qt.Key_3, Qt.Key_4, Qt.Key_5, Qt.Key_1, Qt.Key_K):
        press(centroids, key)
    centroids.clicked = (1.0, 1.0)
    press(centroids, Qt.Key_P)  # wrong frame: must be refused
    assert centroids.pupil == marks.pupil
    centroids.workers_field.setText("2")
    answer("getSaveFileName", tmp_path / "eye_tracking")
    centroids.track()
    assert not errors
    assert (tmp_path / "eye_tracking.h5").exists()

    (tmp_path / "in.yaml").write_text(yaml.safe_dump(POINTS))
    geometry.load_geometry(tmp_path / "in.yaml")
    answer("getSaveFileName", tmp_path / "rig")
    geometry.save_geometry()
    assert yaml.safe_load((tmp_path / "rig.yaml").read_text()) == geometry.points

    gaze.load_video(str(path))
    gaze.load_tracking(str(tmp_path / "eye_tracking.h5"))
    gaze.load_geometry(str(tmp_path / "rig.yaml"))
    assert gaze.process(), errors
    original = gaze.result.eye["mean"].copy()
    assert np.nanmax(np.abs(original - truth)) < 0.7
    combo = gaze.plots[0][2]
    for index in range(combo.count()):
        combo.setCurrentIndex(index)

    def edit(key, first, last):
        press(gaze, Qt.Key_V)
        for row in (first, last):
            gaze.frame_slider.setValue(row)
            press(gaze, Qt.Key_Space)
        press(gaze, key)

    edit(Qt.Key_I, 30, 33)
    edit(Qt.Key_B, 50, 45)  # marked right to left
    interpolated = gaze.result.interpolated.nonzero()[0].tolist()
    assert interpolated == [30, 31, 32, 33]
    assert gaze.result.blinks[45:51].all()
    edited = gaze.result.eye["mean"].copy()
    assert gaze.process()  # edits survive recomputing
    np.testing.assert_array_equal(gaze.result.eye["mean"], edited)
    answer("getSaveFileName", tmp_path / "out")
    gaze.save()
    data, attributes = load_gaze(tmp_path / "out.h5")
    np.testing.assert_array_equal(data["gaze_eye"]["mean"], edited)
    assert set(data["gaze_world"]) == {*attributes["leds"], "mean"}
    press(gaze, Qt.Key_Z)
    press(gaze, Qt.Key_M)
    np.testing.assert_array_equal(gaze.result.eye["mean"], original)
    assert not errors
    window.close()
    app.processEvents()


def test_remove_single_marks(recording, monkeypatch):
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QInputDialog

    from corneal_gaze.app import create_window

    path, marks, _ = recording
    app = QApplication.instance() or QApplication([])
    window = create_window()
    window.show()
    tab = window.centroids_tab
    tab.load_video(str(path))
    tab.canvas.draw()

    def click_image(xy):
        """A real mouse click on the canvas at an image position."""
        tab.canvas.draw()
        x, y = tab.axis.transData.transform(xy) / tab.canvas.device_pixel_ratio
        QTest.mouseClick(tab.canvas, Qt.LeftButton, Qt.NoModifier, QPoint(round(x), round(tab.canvas.height() - y)))

    def click_list(text):
        item = next(i for i in map(tab.mark_list.item, range(tab.mark_list.count())) if i.text().startswith(text))
        center = tab.mark_list.visualItemRect(item).center()
        QTest.mouseClick(tab.mark_list.viewport(), Qt.LeftButton, Qt.NoModifier, center)

    def mark_all():
        for key, xy in ((Qt.Key_P, marks.pupil), (Qt.Key_C, marks.camera)):
            tab.clicked = xy
            QTest.keyClick(tab, key)
        for name, xy in marks.leds.items():
            monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, name=name, **k: (name, True)))
            tab.clicked = xy
            QTest.keyClick(tab, Qt.Key_F)

    mark_all()
    names = list(marks.leds)
    QTest.keyClick(tab, Qt.Key_Delete)  # nothing selected: nothing may be removed
    assert tab.pupil and tab.camera and list(tab.leds) == names

    # Click a mark in the image, then press Delete.
    click_image(marks.leds[names[0]])
    assert tab._selected() == ("led", names[0])
    QTest.keyClick(tab, Qt.Key_Delete)
    assert list(tab.leds) == names[1:]
    assert tab.pupil == marks.pupil and tab.camera == marks.camera
    assert tab.reference_frame == 0

    # A click away from every mark selects nothing.
    click_image((2, 2))
    assert tab._selected() is None and not tab.remove_button.isEnabled()

    # Click a mark in the list, then press the button. Rows without a mark cannot be selected.
    click_list("Pupil")
    QTest.mouseClick(tab.remove_button, Qt.LeftButton)
    assert tab.pupil is None and tab.camera == marks.camera
    with pytest.raises(ValueError, match="pupil"):
        tab.marks()
    click_list("Pupil")
    assert tab._selected() is None

    # Keys must reach the tab after a list click even if a text field had the focus.
    tab.frame_field.setFocus()
    click_list("Camera")
    assert not tab.frame_field.hasFocus()
    QTest.keyClick(tab, Qt.Key_Backspace)
    assert tab.camera is None

    # A crop corner can be removed too; removing the last mark frees the reference frame.
    tab.clicked = (5.0, 5.0)
    QTest.keyClick(tab, Qt.Key_L)
    click_list("Crop")
    QTest.keyClick(tab, Qt.Key_Delete)
    assert not tab.crop_corners
    for name in names[1:]:
        click_list(f"LED {name}")
        QTest.keyClick(tab, Qt.Key_Delete)
    assert not tab.leds and tab.reference_frame is None
    tab.go_to_frame(3)
    mark_all()
    assert tab.reference_frame == 3 and tab.marks().leds == marks.leds
    window.close()
    app.processEvents()
