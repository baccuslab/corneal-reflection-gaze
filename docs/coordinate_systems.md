# Coordinate systems

The full derivation is in the appendix of the [preprint](https://doi.org/10.64898/2026.06.08.731021). This page lists
the conventions the software uses.

## World

A right-handed Cartesian frame fixed to the rig, used in geometry files:

- **x**: lateral, across the table
- **y**: depth, towards the display
- **z**: up

Any length unit works if every position uses the same one. The origin can be anywhere, because all positions are
measured relative to the eye when the file is loaded.

## Eye

Centred on the eye. The **z** axis points at the camera, **x** is horizontal, and **y** completes the right-handed set.
Directions are written as (elevation, azimuth) relative to the camera axis, so looking straight at the camera is (0, 0).
Positive elevation is towards +y (up) and positive azimuth is towards +x.

This frame is built from the camera position alone. It matches the image axes only if the camera is not rolled, so
**level the camera** before recording.

## Image

Pixel coordinates in the video frame, x to the right and y down. The model uses only ratios of displacements along the
same axis, so the direction of each axis and the size of a pixel do not matter.

## World-frame gaze

Eye-frame gaze is rotated back into world axes and expressed as:

- **elevation**: angle above the horizontal plane
- **azimuth**: angle from +x towards +y, from -180° to 180°

If your gaze crosses ±180° azimuth, unwrap the trace before filtering or averaging it (`numpy.unwrap(a, period=360)`).
