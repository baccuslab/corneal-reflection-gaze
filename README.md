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

You need Python 3.9 or newer. We recommend installing into a *virtual environment*, a folder that holds this program's
packages separately from the rest of your system.

### Linux

1. Install Python's virtual environment support and git. On Ubuntu or Debian:

   ```bash
   sudo apt update
   sudo apt install python3 python3-venv git
   ```

2. Download the code:

   ```bash
   git clone https://github.com/baccuslab/corneal-reflection-gaze.git
   cd corneal-reflection-gaze
   ```

3. Create a virtual environment in a folder called `.venv` and activate it. Your prompt then starts with `(.venv)`:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install the program and its dependencies into it:

   ```bash
   python -m pip install --upgrade pip
   pip install .
   ```

5. Start the program:

   ```bash
   corneal-gaze
   ```

You only do this once. In every new terminal, activate the environment before starting the program:

```bash
cd corneal-reflection-gaze
source .venv/bin/activate
corneal-gaze
```

`deactivate` leaves the environment. To uninstall everything, delete the `.venv` folder.

### macOS and Windows

Install [Python](https://www.python.org/downloads/) and [git](https://git-scm.com/downloads), then follow steps 2 to 5
above. Step 3 is the same on macOS. In Windows PowerShell, use this instead:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

### Optional: ffmpeg

The **Crop** button also needs [ffmpeg](https://ffmpeg.org/download.html) (`sudo apt install ffmpeg`,
`brew install ffmpeg` or `winget install ffmpeg`). Everything else works without it.

### If the window does not open on Linux

If you see an error about the Qt platform plugin "xcb", install the libraries Qt depends on:

```bash
sudo apt install libgl1 libegl1 libxkbcommon-x11-0 libdbus-1-3 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
  libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0
```

## Try it

The repository includes a short [artificial-eye recording](examples/artificial_eye) with its geometry and encoder
trace. The program's default settings are a starting point for mouse eyes, so for this recording enter the values below.

**Tracking (1. Centroids).** Load `examples/artificial_eye/eye.mp4`, go to frame 646 and enter:

| | power | small gauss | large gauss | threshold | min area | max distance |
| --- | --- | --- | --- | --- | --- | --- |
| **Pupil** | 1 | 40 | 50 | 180 | 0 | 0 |
| **LED** | 1 | 3 | 11 | 95 | 0 | 0 |

Then mark these points on frame 646 (click, then press the key). A few pixels either way makes no difference.

| Point | Key | Position (x, y) |
| --- | --- | --- |
| Pupil | `P` | (456, 289) |
| Camera LED | `C` | (312, 76) |
| `ne` | `F` | (230, 141) |
| `nw` | `F` | (574, 47) |
| `se` | `F` | (118, 483) |
| `sw` | `F` | (768, 261) |

Your screen should look like the picture [below](#1-centroids-find-the-pupil-and-reflections). Tick **All frames** and
click **Track section**.

**Gaze (3. Gaze Estimation).** Load `eye.mp4`, your tracking file and `geometry.yaml`. Set **LED threshold** to 40, leave
the rest as it is, and click **Compute gaze**. To skip the tracking step, load the supplied `eye_tracking.h5`.

The [example's own page](examples/artificial_eye) describes the files.
[`examples/tutorial.ipynb`](examples/tutorial.ipynb) does the same from Python: run `pip install ".[examples]"`, then
`jupyter notebook examples/tutorial.ipynb`.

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

![Centroids tab](docs/images/centroids.png)

1. **Load video**. To crop it first, click the upper-left corner and press `L`, click the lower-right corner and press
   `R`, then click **Crop**. The cropped video is loaded automatically.
2. Go to a frame where the pupil and every reflection are clearly visible. This is the *reference frame*, and all marks
   must be made on it. Click each point, then press:

   | Key | Marks |
   | --- | --- |
   | `P` | pupil |
   | `C` | reflection of the LED on the camera |
   | `F` | reflection of a fiducial LED; enter its name, **exactly as in the geometry file** |

   To remove a single mark, click it in the image or in the list on the right (a green ring shows which one is
   selected), then press `Delete` or click **Remove mark**. To move a mark, click the new position and press its key
   again. `Esc` removes all marks.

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
