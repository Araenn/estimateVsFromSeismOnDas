"""Memory-mapped reader for exported LYBI/LYBO earthquake matrices.

No integration, sensitivity conversion or additional spatial decimation is
applied: NPY signals are used as supplied. Channel indices refer to the original
grid np.arange(channel_start, channel_stop, channel_step), not matrix indices.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import math
import operator
import re

import numpy as np


_NAME = re.compile(
    r"(?P<cable>LYBI|LYBO)_(?P<event>\d{8}T\d{6})_"
    r"(?P<timestamp>\d+(?:\.\d+)?)_(?P<fs>\d+(?:\.\d+)?)Hz\.npy",
    re.IGNORECASE,
)


def _close_array(array):
    mapping = getattr(array, "_mmap", None)
    if mapping is not None:
        mapping.close()


def npy_filename_metadata(path):
    """Keep the earthquake UTC time separate from the recording start UTC."""
    path = Path(path).expanduser().resolve()
    match = _NAME.fullmatch(path.name)
    if match is None:
        raise ValueError(f"{path.name}: expected LYBI/LYBO_YYYYMMDDTHHMMSS_POSIX_40Hz.npy.")
    fs = float(match['fs'])
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("The filename sampling rate must be positive and finite.")
    event = datetime.strptime(match['event'], '%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc)
    start = datetime.fromtimestamp(float(match['timestamp']), timezone.utc)
    return dict(path=str(path), cable=match['cable'].upper(), fs_in=fs,
                event_time_utc=event.isoformat(), recording_start_utc=start.isoformat(),
                recording_start_timestamp=start.timestamp())


def read_npy_metadata(path, base_dx_m, channel_start=1250, channel_stop=30000,
                      channel_step=3, channel_axis=None):
    """Read the header only; identify axes using the documented channel grid.

    base_dx_m is the spacing BEFORE spatial decimation. Matrix spacing is
    base_dx_m * channel_step. Never infer axes from the largest dimension.
    """
    info = npy_filename_metadata(path)
    if base_dx_m is None or not np.isfinite(base_dx_m) or base_dx_m <= 0:
        raise ValueError("Set NPY_BASE_DX_M (or --base-dx-m) to the original channel spacing in metres.")
    try:
        first, stop, step = map(operator.index, (channel_start, channel_stop, channel_step))
    except TypeError as exc:
        raise ValueError("NPY channel start/stop/step must be integers.") from exc
    if first < 0 or stop <= first or step <= 0:
        raise ValueError("Invalid NPY channel range; use a positive step and stop > start >= 0.")
    channels = np.arange(first, stop, step)
    if len(channels) < 2:
        raise ValueError("At least two recorded channels are required.")
    array = np.load(info['path'], mmap_mode='r', allow_pickle=False)
    try:
        if array.ndim != 2 or array.dtype.kind not in 'fiu':
            raise ValueError(f"{path}: expected a real numeric 2D array, got {array.shape}, {array.dtype}.")
        if channel_axis is None:
            axes = [i for i, size in enumerate(array.shape) if size == len(channels)]
            if len(axes) != 1:
                raise ValueError(
                    f"Cannot identify channel axis for {array.shape}: expected {len(channels)} channels "
                    f"from np.arange({first}, {stop}, {step}). Check the channel range; "
                    "set NPY_CHANNEL_AXIS/--channel-axis for an ambiguous square matrix.")
            axis = axes[0]
        else:
            if channel_axis not in (0, 1):
                raise ValueError("NPY channel axis must be 0, 1 or None.")
            axis = int(channel_axis)
            if array.shape[axis] != len(channels):
                raise ValueError(f"Channel axis {axis} has {array.shape[axis]} entries; expected {len(channels)}.")
        count = int(array.shape[1 - axis])
        if count < 8:
            raise ValueError(f"{path}: recording contains fewer than eight samples.")
        shape, dtype = list(array.shape), str(array.dtype)
    finally:
        _close_array(array)
    stat = Path(info['path']).stat()
    duration = count / info['fs_in']
    end = datetime.fromisoformat(info['recording_start_utc']) + timedelta(seconds=duration)
    return dict(info, shape=shape, dtype=dtype, channel_axis=axis,
                n_channels=len(channels), n_samples=count,
                absolute_channels=channels, dist_m=channels.astype(float) * base_dx_m,
                header_dx=float(base_dx_m), dx=float(base_dx_m) * step,
                duration_s=duration, recording_end_utc=end.isoformat(),
                source_size_bytes=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
                original_channel_start=first, original_channel_stop=stop,
                original_channel_step=step)


def sample_window(metadata, time_window_s=None):
    """Return half-open sample bounds; offsets are from the POSIX recording start."""
    if time_window_s is None:
        return 0, metadata['n_samples']
    values = np.asarray(time_window_s, dtype=float)
    duration, fs = metadata['duration_s'], metadata['fs_in']
    if (values.shape != (2,) or not np.all(np.isfinite(values))
            or not 0 <= values[0] < values[1] <= duration + 1e-9):
        raise ValueError(f"NPY_TIME_WINDOW_S must satisfy 0 <= start < end <= {duration:g} seconds.")
    # Include exactly samples whose timestamps satisfy start <= t < end.
    first, stop = (int(math.ceil(float(value) * fs - 1e-9)) for value in values)
    stop = min(stop, metadata['n_samples'])
    if stop - first < 8:
        raise ValueError("Selected NPY time window contains fewer than eight samples.")
    return first, stop


def load_npy_chunk(acquisition, chx):
    """Copy only the selected consecutive channel block; return [channel, time]."""
    indices = np.asarray(chx)
    if (indices.ndim != 1 or not len(indices) or np.any(np.diff(indices) != 1)
            or np.any(indices != indices.astype(int))
            or indices[0] < 0 or indices[-1] >= acquisition['n_channels']):
        raise ValueError("NPY channel blocks must be consecutive valid recorded indices.")
    first, stop = int(indices[0]), int(indices[-1]) + 1
    samples = slice(acquisition['sample_start'], acquisition['sample_stop'])
    array = np.load(acquisition['source_path'], mmap_mode='r', allow_pickle=False)
    try:
        if list(array.shape) != acquisition['source_shape']:
            raise ValueError("NPY matrix shape changed after metadata discovery.")
        view = (array[first:stop, samples] if acquisition['channel_axis'] == 0
                else array[samples, first:stop].T)
        data = np.array(view, dtype=float, copy=True)
    finally:
        _close_array(array)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite samples in recorded channels {first}–{stop - 1}; inspect the input.")
    return data


def npy_analysis_identity(acquisition):
    """Include cable, event, recording start and sample window in output names."""
    first, stop = acquisition['sample_start'], acquisition['sample_stop']
    stem = Path(acquisition['source_path']).stem.replace('.', 'p')
    start = datetime.fromisoformat(acquisition['selected_start_utc'])
    end = datetime.fromisoformat(acquisition['selected_end_utc'])
    label = lambda t: t.strftime('%Y-%m-%d %H:%M:%S.%f').rstrip('0').rstrip('.') + ' UTC'
    return dict(analysis_id=f"{stem}_samples{first}-{stop}",
                analysis_title=(f"{acquisition['cable']} earthquake {acquisition['event_time_utc']} | "
                                f"{label(start)}–{label(end)}"),
                time_start_label=label(start), time_end_label=label(end))
