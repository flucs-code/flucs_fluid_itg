"""
Mean scalar diagnostics and profile amplitudes in ITG turbulence.
"""

import pathlib as pl
import shutil

import numpy as np
import numpy.testing as npt
import pytest
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from netCDF4 import Dataset

RTOL = 0.05
ATOL = 0.001

################################################################################
# Helpers
################################################################################


def _sampling_mask(output, duration):
    """
    Select the full continuation using elapsed time, allowing either clock.
    """
    time = np.asarray(np.ma.filled(output["time"][:], np.nan))
    assert time.ndim == 1 and time.size >= 2
    assert np.all(np.isfinite(time))
    assert np.all(np.diff(time) > 0)
    elapsed_time = time - time[0]
    assert elapsed_time[-1] >= duration, (
        f"Output does not cover the complete {duration}-unit sampling period."
    )
    mask = (elapsed_time >= 0.0) & (elapsed_time <= duration)
    assert np.count_nonzero(mask) >= 2
    return mask


################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
def test_mean_heatflux_free_energy_and_profiles(tmp_path):
    """
    Reproduce scalar means and profile amplitudes over the full continuation.
    """
    reference_dir = pl.Path(__file__).parent / "ivanov2020_baseline"

    initial_restart = tmp_path / "restart.initial.nc"
    shutil.copy2(reference_dir / initial_restart.name, initial_restart)

    with (
        (tmp_path / "output.log").open("x", encoding="utf-8") as log_file,
        FlucsLogHandler(log_file, keep_stdout=True),
    ):
        with create_test_system(reference_dir / "input.toml", tmp_path) as (
            flucs_input,
            solver,
            _,
        ):
            duration = flucs_input["time.tfinal"]
            solver.run()

    # Compare means over the same elapsed-time interval in both runs.
    with (
        Dataset(tmp_path / "output.0d.nc") as actual,
        Dataset(reference_dir / "output.0d.nc") as expected,
    ):
        actual_output = actual.groups["0"]
        # Exclude earlier groups if the reference contains appended restarts.
        expected_output = expected.groups[max(expected.groups, key=int)]
        actual_mask = _sampling_mask(actual_output, duration)
        expected_mask = _sampling_mask(expected_output, duration)

        for diagnostic, name in (
            ("heatflux", "heatflux"),
            ("free_energy", "W"),
            ("free_energy", "dWdt_coll"),
        ):
            # Treat missing samples as NaNs so the comparison fails.
            actual_values = np.ma.filled(
                actual_output.groups[diagnostic][name][:], np.nan
            )
            expected_values = np.ma.filled(
                expected_output.groups[diagnostic][name][:], np.nan
            )
            assert np.all(np.isfinite(actual_values[actual_mask]))
            assert np.all(np.isfinite(expected_values[expected_mask]))
            actual_mean = np.average(actual_values[actual_mask])
            expected_mean = np.average(expected_values[expected_mask])

            npt.assert_allclose(
                actual_mean,
                expected_mean,
                rtol=RTOL,
                atol=ATOL,
                equal_nan=False,
                err_msg=f"Mean {diagnostic}/{name}",
            )

    # Compare profile amplitudes without fixing the position of zonal flows.
    with (
        Dataset(tmp_path / "output.1d.nc") as actual,
        Dataset(reference_dir / "output.1d.nc") as expected,
    ):
        actual_output = actual.groups["0"]
        expected_output = expected.groups[max(expected.groups, key=int)]
        actual_mask = _sampling_mask(actual_output, duration)
        expected_mask = _sampling_mask(expected_output, duration)

        for diagnostic, name in (
            ("zonal_profiles", "phi"),
            ("zonal_profiles", "T"),
            ("momentum_flux", "Pi_phi"),
            ("momentum_flux", "Pi_T"),
            ("momentum_flux", "Pi_d"),
        ):
            actual_profiles = np.array(
                np.ma.filled(actual_output.groups[diagnostic][name][:], np.nan),
                dtype=np.float64,
            )[actual_mask]
            expected_profiles = np.array(
                np.ma.filled(
                    expected_output.groups[diagnostic][name][:], np.nan
                ),
                dtype=np.float64,
            )[expected_mask]

            assert np.all(np.isfinite(actual_profiles))
            assert np.all(np.isfinite(expected_profiles))

            # Remove the arbitrary constant in each zonal potential profile.
            if name == "phi":
                actual_profiles -= np.average(
                    actual_profiles, axis=1, keepdims=True
                )
                expected_profiles -= np.average(
                    expected_profiles, axis=1, keepdims=True
                )

            # Take the spatial RMS of each profile, then average over time.
            actual_rms = np.sqrt(np.average(actual_profiles**2, axis=1))
            expected_rms = np.sqrt(np.average(expected_profiles**2, axis=1))

            npt.assert_allclose(
                np.average(actual_rms),
                np.average(expected_rms),
                rtol=RTOL,
                atol=ATOL,
                equal_nan=False,
                err_msg=f"Mean spatial RMS of {diagnostic}/{name}",
            )
