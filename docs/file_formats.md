# File formats

## Geometry (`.yaml`)

A list of points. Each has a `label`, `coordinates` (`x`, `y`, `z`) and a `tag`:

| Tag | Meaning | How many |
| --- | --- | --- |
| `E` | eye | exactly 1 |
| `C` | camera | exactly 1 |
| `F` | fiducial LED | 2 or more |

```yaml
- label: se
  tag: F
  coordinates: {x: -1.4, y: 7.05, z: 11.75}
```

LED labels must be the same as the names you give the LEDs in the Centroids tab. See
[`geometries/example_rig.yaml`](../geometries/example_rig.yaml).

## Tracking (`_tracking.h5`), saved by the Centroids tab

N is the number of tracked frames. Positions are (x, y) in pixels, and undetected positions are NaN.

| Dataset | Shape | Contents |
| --- | --- | --- |
| `frame_idxs` | N | video frame number of each row |
| `status` | N | 0 tracked, 1 pupil or LED not detected, 2 frame unreadable |
| `pupil/position`, `pupil/area` | N×2, N | pupil centroid and area (px²) |
| `camera/position` | N×2 | reflection of the LED on the camera |
| `leds/<name>` | N×2 | reflection of each fiducial LED |
| `lamp/area` | N | area of the largest bright reflection (px²), used for blink detection |

Attributes: `reference_frame`, `settings` (JSON with the detection parameters), `software_version`.

## Gaze (`_gaze.h5`), saved by the Gaze Estimation tab

Angles are **(elevation, azimuth) in degrees**. Blink frames are NaN.

| Dataset | Shape | Contents |
| --- | --- | --- |
| `gaze_eye/<name>` | N×2 | gaze relative to the camera axis, from one LED |
| `gaze_eye/mean` | N×2 | average over the LEDs used |
| `gaze_world/<name>`, `gaze_world/mean` | N×2 | the same in rig coordinates |
| `frame_idxs` | N | video frame number of each row |
| `blinks` | N | all blink frames, automatic and manual |
| `manual_blinks` | N | frames marked as blinks by hand |
| `interpolated` | N | frames filled by hand, or where the pupil position was interpolated |
| `led_reconstructed/<name>` | N | frames where this LED's position was inferred from the others |

Attributes: `leds`, `calibration_offset` (x, y in px), `calibration_*_disagreement` (degrees, before and after
calibration), `calibration_at_search_limit`, `settings` and `edits` (JSON), `software_version`.

```python
from corneal_gaze.files import load_gaze

data, attributes = load_gaze("eye_gaze.h5")
elevation, azimuth = data["gaze_world"]["mean"].T
```
