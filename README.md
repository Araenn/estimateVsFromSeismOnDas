# Earthquake resonance analysis from LYBI / LYBO NPY exports

This package adapts the supplied resonance-picking code to numeric two-dimensional
`.npy` files, while retaining the original HDF5 input option. Plot labels, settings
and exported tables are in English.

## Run one earthquake

Extract the archive, open a terminal in its `seismic_npy_support` directory and run:

```bash
python estimate_vs_from_seism.py \
  --input "/path/to/LYBI_20220819T091909_1660900455_40Hz.npy" \
  --output-dir "/path/to/results_2022"
```

The preview opens first. Close it to start the existing interactive fs1/fs2 picking.
Clicks are saved while picking. Re-running the same analysis reloads compatible
spectra and picks. Results are saved under `results_2022/LYBI/` or
`results_2022/LYBO/`, with a distinct ID for each file and selected sample window.

Instead of command-line arguments, edit `NPY_INPUT` and `SAVE_DIR` at the top of
`estimate_vs_from_seism.py`, then run `python estimate_vs_from_seism.py`.
`INPUT_FORMAT = "npy"` is the new default.

## Process multiple files

```bash
python estimate_vs_from_seism.py \
  --input "/media/lea/Expansion/Lea_Earthquakes" \
  --pattern "LYBI*.npy" \
  --output-dir "/path/to/results_2022"
```

Files are processed in filename order, with picking for each file before the next.
Use `--pattern "LYBO*.npy"` for the outer cable. A supplied `--cable-csv` must only
be used for its own cable; a mixed LYBI/LYBO batch with one geometry is rejected.

To calculate all PSD caches and preview PNGs before manual picking:

```bash
python estimate_vs_from_seism.py \
  --input "/media/lea/Expansion/Lea_Earthquakes" \
  --pattern "LYBI*.npy" \
  --output-dir "/path/to/results_2022" \
  --spectra-only --no-preview
```

Then rerun without `--spectra-only` to pick using those caches.

## Time interpretation

For `LYBI_20220819T091909_1660900455_40Hz.npy`:

- Cable: LYBI (inner cable; LYBO is the outer cable).
- Earthquake label: 2022-08-19 09:19:09 UTC.
- Recording start: POSIX 1660900455 = 2022-08-19 09:14:15 UTC.
- Sampling rate: 40 Hz, read from the filename.
- Recording duration: sample count divided by the sampling rate, read from the
  actual matrix rather than forced to 10 minutes.

The complete recording is analysed by default. The HDF5 `T_START` / `T_END`
parameters are ignored for NPY input. To select a shorter interval, use offsets
from the **recording start**, for example:

```bash
python estimate_vs_from_seism.py \
  --input "/path/to/LYBI_20220819T091909_1660900455_40Hz.npy" \
  --time-window-s 240 420 --output-dir "/path/to/results_2022"
```

This selects [09:18:15, 09:21:15) UTC for that filename, if the file covers it.
Out-of-range windows are rejected. Fractional-second offsets are supported.

## Channel geometry: check the spacing assumption

The supplied README states:

```python
channels = np.arange(1250, 30000, 3)
```

This is 9584 stored channels, ending at original channel 29999. The code maps
matrix indices back to these original channel numbers; it does not decimate again.

Following the user's provisional value, the default is:

```python
NPY_BASE_DX_M = 4.08  # metres per original channel, BEFORE the factor of 3
```

Consequently, adjacent stored channels are **12.24 m** apart and absolute cable
positions run from **5100.00 m to 122395.92 m** for the complete documented grid.
This is an assumption, not metadata recovered from the NPY array. Confirm it
against the original acquisition before interpreting distances or attaching a
geometry CSV. If 4.08 m is instead the spacing **after** the factor of 3, set
`NPY_BASE_DX_M = 1.36`, or pass `--base-dx-m 1.36`.

Other explicit parameters at the top of the main script are:

- `NPY_CHANNEL_START`, `NPY_CHANNEL_STOP`, `NPY_CHANNEL_STEP`: the original exported
  channel grid. Change these if another export uses a different selection.
- `NPY_CHANNEL_AXIS = None`: identify the channel axis by the expected count.
  Both `[channels, samples]` and `[samples, channels]` work. Square ambiguous
  arrays require `--channel-axis 0` or `--channel-axis 1`.
- `NPY_DISTANCE_ORIGIN_M = 0.0`: output distances along the full cable. Use
  `--cable-origin-m VALUE` to subtract a fixed physical section origin.
- `SECTION_START_M`, `MAX_DISTANCE_KM`: optional physical section selection,
  relative to the selected origin.
- `CHAN_START`, `CHAN_END`: optional inclusive **stored-matrix index** limits,
  distinct from original channel numbers.

The original HDF5 `CABLE_ORIGIN_M` is not automatically applied to the 2022 files.
The program prints the detected shape, axis, rate, UTC times, channel mapping and
distance range before computing spectra. Geometry changes invalidate old caches
and incompatible picks must be repicked (`REUSE_PICKS=False`) or kept in a separate
output directory.

## Signal processing and model

NPY arrays are memory-mapped with `allow_pickle=False`, then copied in channel
blocks (`CHUNK_CHANNELS`). Object arrays, complex arrays, incompatible shapes and
non-finite signal samples fail with an explicit error. The entire matrix is not
copied into RAM.

NPY values are used as supplied: no unwrapping, time integration, sensitivity
conversion, common-mode removal or extra spatial decimation is added. Their
physical units cannot be recovered from the NPY filename. The existing resampling,
fourth-order Butterworth bandpass, Welch PSD, normalization for display, optional
spatial smoothing, manual fs1/fs2 picking and resonance model are retained.
At 40 Hz, the default processing band is 0.3–19 Hz. Input rates below `FS_OUT`
are not upsampled; the band is capped below the available Nyquist frequency.

`BUILD_MODEL=True` retains the existing assumed mean shear-wave speed `CS_AVG`.
The old outer-cable geometry is not applied to LYBI. By default `NPY_CABLE_CSV=None`:
water depths are exported as NaN and the Vs section is plotted as depth below the
seabed. To add bathymetry, configure the correct geometry and `BATHY_PATH`, or pass
`--cable-csv "/path/to/inner_cable_positions.csv"` for a LYBI-only run. The geometry
must use the same physical distance origin and channel spacing as the analysis.
Use `--no-model` for frequency picking without model building.

## Merge completed earthquake analyses

```bash
python merge_resonance_events.py --folder "/path/to/results_2022/LYBI"
```

Merge each cable separately. The merger supports the new event IDs and checks
that explicit cable labels and distance origins are compatible. It retains the
existing common-grid alignment, median and standard-deviation exports.

## Original HDF5 recordings

Set `DAS_FOLDER`, `EVENT_ID`, `T_START`, `T_END`, the original geometry settings
and `SAVE_DIR`, then run:

```bash
python estimate_vs_from_seism.py --format hdf5
```

NPY time and geometry parameters do not affect that input path.

## Dependencies and validation

Core dependencies: Python 3, NumPy, SciPy, pandas and Matplotlib. Interactive
picking needs a working Matplotlib GUI backend in the user's environment.
HDF5 input also needs h5py; bathymetry loading needs xarray, pyproj and an
appropriate NetCDF backend.

```bash
python -m unittest discover -s tests -v
```

Ten synthetic tests check filename times, original-channel mapping, effective
spacing, axis detection, exact sample-window selection, PSD agreement with a
direct SciPy reference, invalid inputs, cache/pick reuse, batch spectra export,
model/table/figure exports, cable isolation, merging and the retained HDF5 reader
path. No actual 2022 NPY file was attached, so real-file shape, signal units and
physical spacing have not been independently verified.
