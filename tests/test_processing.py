import numpy as np
import pytest
from synthetic import CAMERA_LED_OFFSET, GEOMETRY, lose, make_tracking

from corneal_gaze.processing import (
    BLINK,
    EXTRAPOLATE,
    INTERPOLATE,
    Edit,
    GazeSettings,
    compute_gaze,
    merge_blinks,
)


def error(result, truth, name="mean"):
    return np.nanmax(np.abs(result.eye[name] - truth))


@pytest.mark.parametrize("leds", [["se", "sw"], ["nw", "sw"], ["nw", "se", "sw"]])
def test_calibration_recovers_the_optical_axis(leds):
    tracking, truth = make_tracking()
    result = compute_gaze(tracking, GEOMETRY, leds)
    np.testing.assert_allclose(result.calibration.offset, -CAMERA_LED_OFFSET, atol=0.06)
    assert not result.calibration.at_search_limit
    assert not result.blinks.any()
    for name in [*leds, "mean"]:
        assert error(result, truth, name) < 0.1


def test_calibration_tolerates_detection_noise():
    tracking, truth = make_tracking(n=600, noise=0.05)
    result = compute_gaze(tracking, GEOMETRY)
    np.testing.assert_allclose(result.calibration.offset, -CAMERA_LED_OFFSET, atol=0.5)
    assert np.nanmean(np.abs(result.eye["mean"] - truth)) < 0.5


def test_search_limit_is_reported():
    tracking, _ = make_tracking()
    assert compute_gaze(tracking, GEOMETRY, settings=GazeSettings(offset_limit=3)).calibration.at_search_limit


def test_one_occluded_led_is_reconstructed():
    tracking, truth = make_tracking()
    lose(tracking, slice(50, 60), "se")
    tracking.leds["sw"][80:90] += 100  # a false detection far away
    result = compute_gaze(tracking, GEOMETRY)
    assert not result.blinks.any()
    assert result.reconstructed["se"].nonzero()[0].tolist() == list(range(50, 60))
    assert result.reconstructed["sw"].nonzero()[0].tolist() == list(range(80, 90))
    assert error(result, truth) < 0.1


def test_two_occluded_leds_are_a_blink():
    tracking, _ = make_tracking()
    lose(tracking, slice(50, 60), "se", "sw")
    result = compute_gaze(tracking, GEOMETRY, settings=GazeSettings(blink_pad=2))
    assert result.blinks.nonzero()[0].tolist() == list(range(48, 60))
    assert np.isnan(result.world["mean"][50:60]).all()


def test_one_occluded_led_with_a_pupil_jump_is_a_blink():
    tracking, _ = make_tracking()
    lose(tracking, slice(50, 53), "se")
    tracking.pupil_area[50:53] *= 4
    assert compute_gaze(tracking, GEOMETRY).blinks[50:53].all()


def test_pupil_jump_alone_is_interpolated():
    tracking, truth = make_tracking()
    tracking.pupil_area[50:52] *= 4
    tracking.pupil[50:52] += 40
    result = compute_gaze(tracking, GEOMETRY)
    assert not result.blinks.any()
    assert result.interpolated[50:52].all()
    assert error(result, truth) < 0.5


def test_lamp_blink_detection():
    tracking, _ = make_tracking()
    tracking.lamp_area[100:110] = 100
    assert not compute_gaze(tracking, GEOMETRY).blinks.any()
    for method in ("Lamp", "Either"):
        settings = GazeSettings(blink_method=method, blink_pad=0)
        assert compute_gaze(tracking, GEOMETRY, settings=settings).blinks.nonzero()[0].tolist() == list(range(100, 110))


def test_merge_blinks():
    blinks = np.zeros(30, dtype=bool)
    blinks[[5, 9, 20]] = True
    assert merge_blinks(blinks, gap=3, pad=0).nonzero()[0].tolist() == [5, 6, 7, 8, 9, 20]
    assert merge_blinks(blinks, gap=2, pad=2).nonzero()[0].tolist() == [3, 4, 5, 7, 8, 9, 18, 19, 20]


def test_edits_change_only_their_frames_and_survive_reprocessing():
    tracking, _ = make_tracking()
    lose(tracking, slice(120, 130), "se", "sw")
    before = compute_gaze(tracking, GEOMETRY)
    edits = [Edit(BLINK, 20, 30), Edit(INTERPOLATE, 117, 129), Edit(EXTRAPOLATE, 60, 62)]
    result = compute_gaze(tracking, GEOMETRY, edits=edits)
    assert result.manual_blinks.nonzero()[0].tolist() == list(range(20, 31))
    assert np.isnan(result.eye["se"][20:31]).all()
    held = result.eye["se"][117:130]
    np.testing.assert_allclose(held, np.tile(np.mean(before.eye["se"][[116, 130]], axis=0), (13, 1)))
    assert not result.blinks[117:130].any()
    gaze = before.eye["se"]
    slope = gaze[59] - gaze[58]
    np.testing.assert_allclose(result.eye["se"][60:63], gaze[59] + slope * np.arange(1, 4)[:, None])
    touched = np.r_[20:31, 60:63, 117:130]
    untouched = np.setdiff1d(np.arange(200), touched)
    np.testing.assert_array_equal(result.eye["mean"][untouched], before.eye["mean"][untouched])
    np.testing.assert_array_equal(np.isnan(result.world["mean"][:, 0]), result.blinks)


def test_extrapolation_backwards_from_the_right_edge():
    tracking, _ = make_tracking()
    lose(tracking, slice(120, 130), "se", "sw")
    gaze = compute_gaze(tracking, GEOMETRY).eye["se"]
    result = compute_gaze(tracking, GEOMETRY, edits=[Edit(EXTRAPOLATE, 127, 129)])
    slope = gaze[131] - gaze[130]
    np.testing.assert_allclose(result.eye["se"][129], gaze[130] - slope)
    np.testing.assert_allclose(result.eye["se"][127], gaze[130] - 3 * slope)


def test_unusable_input_is_explained():
    tracking, _ = make_tracking()
    with pytest.raises(ValueError, match="not tracked"):
        compute_gaze(tracking, GEOMETRY, ["se", "ne"])
    with pytest.raises(ValueError, match="At least two"):
        compute_gaze(tracking, GEOMETRY, ["se"])
    tracking.reference_frame = 900
    with pytest.raises(ValueError, match="reference frame"):
        compute_gaze(tracking, GEOMETRY)
