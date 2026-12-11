"""Shared helpers for the cold-ion ITG profile plotting scripts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProfileAverage:
    """Loaded profile average and its validated group metadata."""

    values: dict[str, np.ndarray]
    x: np.ndarray
    parameters: dict[str, float]
    gamma_max: float
    duration: float
    time_min: float
    time_max: float
    input_files: list[dict]
    contributing_groups: tuple[int, ...]


def parse_time_window(value: str) -> tuple[float, float]:
    """Parse a ``START:END`` time-window command-line value."""

    pieces = value.split(":")
    if len(pieces) != 2:
        raise ValueError("time must have the form START:END")
    try:
        start, end = (float(piece) for piece in pieces)
    except ValueError:
        raise ValueError("START and END must both be floats") from None
    if not np.isfinite(start) or not np.isfinite(end):
        raise ValueError("START and END must both be finite")
    if end <= start:
        raise ValueError("END must be greater than START")
    return start, end


def _time_close(first: float, second: float) -> bool:
    scale = max(1.0, abs(first), abs(second))
    return bool(np.isclose(first, second, rtol=1e-12, atol=1e-14 * scale))


def validate_time_segments(
    times: list[np.ndarray],
    name: str = "Time",
    *,
    require_nonempty: bool = False,
) -> list[np.ndarray]:
    """Validate and convert restart-separated time coordinates."""

    validated = []
    previous_end = None
    for group_time in times:
        time = np.asarray(group_time, dtype=float)
        if time.ndim != 1 or (require_nonempty and not time.size):
            qualifier = "non-empty and " if require_nonempty else ""
            raise ValueError(
                f"{name} time coordinates must be {qualifier}one-dimensional."
            )
        if time.size and not np.all(np.isfinite(time)):
            raise ValueError(f"{name} time coordinates must be finite.")
        if time.size > 1 and np.any(np.diff(time) <= 0.0):
            raise ValueError(
                f"{name} times must increase strictly within each group."
            )
        if (
            time.size
            and previous_end is not None
            and time[0] < previous_end
            and not _time_close(float(time[0]), previous_end)
        ):
            raise ValueError(
                f"{name} output groups overlap for positive duration."
            )
        if time.size:
            previous_end = float(time[-1])
        validated.append(time)

    return validated


def _validate_consistent(
    values: list,
    contributing: list[int],
    name: str,
) -> None:
    reference = np.asarray(values[contributing[0]])
    if not np.all(np.isfinite(reference)):
        raise ValueError(f"Non-finite {name!r} in a contributing output group.")
    for index in contributing[1:]:
        candidate = np.asarray(values[index])
        if (
            reference.shape != candidate.shape
            or not np.all(np.isfinite(candidate))
            or not np.allclose(reference, candidate, rtol=1e-10, atol=1e-12)
        ):
            raise ValueError(
                f"Inconsistent {name!r} across contributing output groups."
            )


def spectral_derivative(
    profile: np.ndarray,
    x: np.ndarray,
    order: int = 1,
) -> np.ndarray:
    """Differentiate real periodic profiles along their final axis."""

    profile = np.asarray(profile)
    x = np.asarray(x, dtype=float)
    if profile.ndim < 1 or x.ndim != 1 or profile.shape[-1] != x.size:
        raise ValueError(
            "The final profile axis must match the one-dimensional x grid."
        )
    if order not in (1, 2):
        raise ValueError("Only first and second derivatives are supported.")
    if x.size < 2:
        raise ValueError("At least two x samples are required.")

    spacing = np.diff(x)
    wavenumber = 2.0 * np.pi * np.fft.fftfreq(x.size, d=spacing[0])
    multiplier = 1j * wavenumber if order == 1 else -(wavenumber**2)
    coefficients = np.fft.fft(profile, axis=-1, norm="forward")
    return np.fft.ifft(
        multiplier * coefficients, axis=-1, norm="forward"
    ).real.astype(profile.dtype, copy=False)


def load_profile_averages(
    post,
    nc_path,
    variables: dict[str, str],
    *,
    groups=None,
    time_min: float | None = None,
    time_max: float | None = None,
    fraction: float | None = None,
) -> ProfileAverage:
    """Load, validate, and average profile variables from a NetCDF output."""

    times = post.load_netcdf_variable(
        nc_path, "time", groups=groups, concatenate=False
    )[0]
    input_files = post.load_netcdf_input_files(nc_path, groups=groups)

    group_values = {}
    variable_grids = {}
    for short_name, variable in variables.items():
        data, _, dimensions = post.load_netcdf_variable(
            nc_path, variable, groups=groups, concatenate=False
        )
        group_values[short_name] = data
        variable_grids[short_name] = [
            dims.get("x", np.array([np.nan])) for dims in dimensions
        ]

    gamma_groups = post.load_netcdf_variable(
        nc_path,
        "zonal_profiles/gamma_max",
        groups=groups,
        concatenate=False,
    )[0]
    gamma_values = []
    for gamma in gamma_groups:
        gamma = np.asarray(gamma)
        if gamma.size == 0:
            gamma_values.append(np.nan)
        elif not np.allclose(gamma, gamma.flat[0], rtol=1e-10, atol=1e-12):
            raise ValueError("gamma_max varies within one output group.")
        else:
            gamma_values.append(float(gamma.flat[0]))

    parameter_keys = {
        "kappaT": "kappaT",
        "chi": "chi",
        "a": "coeffa",
        "b": "coeffb",
    }
    parameters = {
        output_name: [
            float(input_file["parameters"][input_name])
            for input_file in input_files
        ]
        for output_name, input_name in parameter_keys.items()
    }
    consistency_values = {**parameters, "gamma_max": gamma_values}

    # Select the averaging window
    if fraction is not None and (time_min is not None or time_max is not None):
        raise ValueError("--fraction cannot be combined with explicit bounds.")
    if fraction is not None and not 0.0 < fraction <= 1.0:
        raise ValueError(
            "--fraction must be greater than zero and at most one."
        )
    if not times:
        raise ValueError("No output groups were selected.")

    times = validate_time_segments(times)
    nonempty = [time for time in times if time.size]
    if not nonempty:
        raise ValueError("Selected output groups contain no samples.")
    available_min = min(float(time[0]) for time in nonempty)
    available_max = max(float(time[-1]) for time in nonempty)

    if fraction is None and time_min is None and time_max is None:
        fraction = 0.2
    if fraction is not None:
        lower = available_max - fraction * (available_max - available_min)
        upper = available_max
    else:
        lower = available_min if time_min is None else float(time_min)
        upper = available_max if time_max is None else float(time_max)

    lower = max(lower, available_min)
    upper = min(upper, available_max)
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError(
            "The selected averaging window has no positive duration."
        )

    # Keep contributing groups separate at restart boundaries
    selections = [(time >= lower) & (time <= upper) for time in times]
    selected_times = []
    contributing = []
    duration = 0.0
    for group_index, (time, selected) in enumerate(zip(times, selections)):
        selected_time = time[selected]
        if selected_time.size < 2:
            continue
        contributing.append(group_index)
        selected_times.append(selected_time)
        duration += float(selected_time[-1] - selected_time[0])

    if duration <= 0.0 or not contributing:
        raise ValueError(
            "The chosen window must contain at least two samples and have "
            "positive duration."
        )

    # Check grids and physical parameters across contributing groups
    first_name = next(iter(variables))
    first_group = contributing[0]
    reference_grid = variable_grids[first_name][first_group]
    for short_name, grids in variable_grids.items():
        _validate_consistent(grids, contributing, f"{short_name} x grid")
        for index in contributing:
            if not np.allclose(
                grids[index], reference_grid, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(
                    f"Variable {short_name!r} uses an incompatible x grid."
                )
    for name, group_parameters in consistency_values.items():
        _validate_consistent(group_parameters, contributing, name)

    # Average profiles using the shared coordinate weighting
    average_time = np.concatenate(selected_times)
    average_boundaries = np.cumsum([time.size for time in selected_times])[:-1]
    averages = {}
    for name, values in group_values.items():
        selected_values = []
        for index, (array, time) in enumerate(zip(values, times)):
            array = np.asarray(array)
            if array.shape[:1] != time.shape:
                raise ValueError(
                    f"Variable {name!r} does not match its time coordinate."
                )
            if index not in contributing:
                continue
            selected_array = array[selections[index]]
            if not np.all(np.isfinite(selected_array)):
                raise ValueError(
                    f"Variable {name!r} contains non-finite samples in the "
                    "selected window."
                )
            selected_values.append(selected_array)
        averages[name] = post.avg(
            np.concatenate(selected_values, axis=0),
            average_time,
            boundaries=average_boundaries,
        )

    return ProfileAverage(
        values=averages,
        x=np.asarray(reference_grid),
        parameters={
            name: values[first_group] for name, values in parameters.items()
        },
        gamma_max=gamma_values[first_group],
        duration=duration,
        time_min=lower,
        time_max=upper,
        input_files=input_files,
        contributing_groups=tuple(contributing),
    )
