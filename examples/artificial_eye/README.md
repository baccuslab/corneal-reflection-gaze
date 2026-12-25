# Artificial-eye example

A recording of a painted metal sphere with a black "pupil", rotated horizontally on a rotary encoder. No animal was
involved.

| File | Contents |
| --- | --- |
| `eye.mp4` | cropped infrared video, 1180 frames |
| `geometry.yaml` | positions of the eye, camera and four LEDs (cm) |
| `encoder.csv` | encoder angle at each video frame, relative to the first frame (degrees) |
| `eye_tracking.h5` | tracking results, so you can go straight to the Gaze Estimation tab |

## Quick look

1. Start the program with `corneal-gaze` and open **3. Gaze Estimation**.
2. Load `eye.mp4`, `eye_tracking.h5` and `geometry.yaml`.
3. Set **LED threshold** to 40 and click **Compute gaze**. On this sphere the SE reflection moves up to about 37 px
   without being occluded, so the default of 30 would flag good frames as blinks. The "se displacement" plot shows the
   movement and the threshold.
4. Choose "mean azimuth (world)" as one of the plots.

## Tracking it yourself

In **1. Centroids**, load `eye.mp4`, go to frame 646, enter these settings, and mark the points below
(click, then press the key).

| | power | small gauss | large gauss | threshold |
| --- | --- | --- | --- | --- |
| Pupil | 1 | 40 | 50 | 180 |
| LED | 1 | 3 | 11 | 95 |

| Point | Key | Position (x, y) |
| --- | --- | --- |
| Pupil | P | (456, 289) |
| Camera LED | C | (312, 76) |
| `ne` | F | (230, 141) |
| `nw` | F | (574, 47) |
| `se` | F | (118, 483) |
| `sw` | F | (768, 261) |

Tick **All frames** and click **Track section**. [`tutorial.ipynb`](../tutorial.ipynb) does the same from Python.
