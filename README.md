# corneal-reflection-gaze

Gaze estimation for head-fixed animals from a single infrared camera, using the pupil and the corneal reflections of
several fixed LEDs. The angular scale comes from the measured 3-D positions of the LEDs, and the position of the camera
axis in the image is found in software, by making the LEDs agree with each other. A graphical interface covers the
whole process, from video to gaze.

This is the software for:

> Au DD\*, Melander JB\*, Weddington JC, Faragalla Y, Alaoui Z, Liu S, Xu Q, Baccus SA (2026).
> **Single-camera, calibration-free gaze estimation using corneal reflections.** bioRxiv.
> [doi:10.64898/2026.06.08.731021](https://doi.org/10.64898/2026.06.08.731021) (\*equal contribution)

![Gaze Estimation tab](docs/images/gaze.png)

## Installation

You need Python 3.9 or newer. In a new environment:

```bash
git clone https://github.com/baccuslab/corneal-reflection-gaze.git
cd corneal-reflection-gaze
pip install .
```

Then start the program:

```bash
corneal-gaze
```

The **Crop** button also needs [ffmpeg](https://ffmpeg.org/download.html) (`sudo apt install ffmpeg`,
`brew install ffmpeg` or `winget install ffmpeg`). Everything else works without it.

If the window does not open on Linux, install the libraries Qt depends on:

```bash
sudo apt install libgl1 libegl1 libxkbcommon-x11-0 libdbus-1-3 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
  libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0
```

## Try it

The repository includes a short [artificial-eye recording](examples/artificial_eye) with its geometry and encoder
trace. Follow the steps there in the interface, or run [`examples/tutorial.ipynb`](examples/tutorial.ipynb) to do the
same from Python (`pip install ".[examples]"`, then `jupyter notebook examples/tutorial.ipynb`).

## Recording requirements

- One infrared camera focused on the eye, with an infrared LED mounted on it as close to the lens as possible.
- At least two more infrared LEDs at fixed, measured positions. Choose positions whose reflections are well separated
  from the camera's reflection both horizontally and vertically.
- The 3-D positions of the eye, camera and LEDs, in one coordinate system and one length unit.
- The camera must be **level** (no roll about its optical axis). Roll mixes elevation and azimuth and is not corrected.
- Nothing may move during the recording: head, camera and LEDs must be rigidly fixed.
- Enough visible light to keep the pupil from dilating fully. Very large pupils have low contrast and are hard to track.

## Workflow

### 1. Centroids: find the pupil and reflections

1. **Load video**. To crop it first, click the upper-left corner and press `L`, click the lower-right corner and press
   `R`, then click **Crop**. The cropped video is loaded automatically.
2. Go to a frame where the pupil and every reflection are clearly visible. This is the *reference frame*, and all marks
   must be made on it. Click each point, then press:

   | Key | Marks |
   | --- | --- |
   | `P` | pupil |
   | `C` | reflection of the LED on the camera |
   | `F` | reflection of a fiducial LED; enter its name, **exactly as in the geometry file** |

3. Tune the detection settings. Press `1` for the raw frame, `2`/`3` for the filtered and thresholded pupil image, and
   `4`/`5` for the same with the LEDs. Aim for one solid blob on the pupil and one on each reflection, and check
   several frames.
4. Choose the frames and click **Track section**. The section must include the reference frame.

| Setting | Effect |
| --- | --- |
| power | raises contrast before filtering |
| small / large gauss | widths of the two Gaussians (px); features between these sizes are kept |
| threshold | brightness cut-off on the filtered image (0-255) |
| min area | ignores smaller blobs (px²); 0 = off |
| max distance | ignores blobs farther than this from the mark (px); 0 = off |

### 2. Geometry: describe the rig

Add the eye, the camera and each LED with **Add point**, or load an existing file. x is lateral, y is depth and z is up.
[`geometries/example_rig.yaml`](geometries/example_rig.yaml) is a complete example. You only need to do this again when
something on the rig moves.

![Geometry tab](docs/images/geometry.png)

### 3. Gaze Estimation: calibrate, check and correct

1. Load the video, the tracking file and the geometry file.
2. Check which LEDs are selected. By default these are the ones far enough from the camera axis in both directions.
3. Click **Compute gaze**. The program detects blinks, fills in single occluded LEDs from the others, finds the camera
   offset, and computes gaze from each LED and their average.
4. Read the summary line. A large remaining disagreement between LEDs means that the geometry, LED names or tracking are
   wrong. A small one is not proof that all is well: with only two LEDs, an offset that makes them agree can often be
   found even when something is wrong. If you have a third LED, check that adding it gives a similar offset.
5. Plot the displacement, pupil change and lamp area traces to set the thresholds (red lines) for your recording.
6. Correct what is left by hand. Press `V`, mark the first and last frame with `Space`, then press:

   | Key | Edit |
   | --- | --- |
   | `B` | mark as blink |
   | `I` | interpolate: hold the average of the values on either side |
   | `E` | extrapolate: continue the trace into the span from its edge |

   `Z` undoes the last edit and `M` removes them all. Edits are kept when you change settings and compute again.
7. **Save gaze**.

**Blink detection** has two methods, which can be combined. *LEDs + pupil* flags frames where two LEDs are lost, or one
LED is lost while the pupil area jumps. *Lamp* flags frames where the largest bright reflection, normally an infrared
flood lamp, shrinks below a fraction of its usual area.

## Output

Gaze is saved in degrees, relative to the camera axis (`gaze_eye`) and in rig coordinates (`gaze_world`):

```python
from corneal_gaze.files import load_gaze

data, attributes = load_gaze("recording_gaze.h5")
elevation, azimuth = data["gaze_world"]["mean"].T
```

See [file formats](docs/file_formats.md) and [coordinate systems](docs/coordinate_systems.md) for details.

## Development

```bash
pip install -e ".[test]"
pytest
```

Bug reports and pull requests are welcome.

## Citation and license

If you use this software, please cite the preprint above; [`CITATION.cff`](CITATION.cff) has the details. The code is
released under the [MIT License](LICENSE).
