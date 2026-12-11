"""
Physical-time means of scalar diagnostics and profile amplitudes in ITG.
"""

import pathlib as pl
import shutil

import numpy as np
import numpy.testing as npt
import pytest
from flucs.postprocessing import FlucsPostProcessing
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from netCDF4 import Dataset

RTOL = 0.05
ATOL = 0.001

################################################################################
# Helpers
################################################################################


def _sampling_window(output, duration):
    """
    Return the selection mask and selected elapsed times for either clock.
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
    return mask, elapsed_time[mask]


################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
def test_mean_heatflux_free_energy_and_profiles(tmp_path):
    """
    Reproduce physical-time means over the selected continuation samples.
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

    # Weight each run by its own saved time intervals within the chosen window.
    with (
        Dataset(tmp_path / "output.0d.nc") as actual,
        Dataset(reference_dir / "output.0d.nc") as expected,
    ):
        actual_output = actual.groups["0"]
        # Exclude earlier groups if the reference contains appended restarts.
        expected_output = expected.groups[max(expected.groups, key=int)]
        actual_mask, actual_time = _sampling_window(actual_output, duration)
        expected_mask, expected_time = _sampling_window(
            expected_output, duration
        )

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
            actual_mean = FlucsPostProcessing.avg(
                actual_values[actual_mask], actual_time
            )
            expected_mean = FlucsPostProcessing.avg(
                expected_values[expected_mask], expected_time
            )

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
        actual_mask, actual_time = _sampling_window(actual_output, duration)
        expected_mask, expected_time = _sampling_window(
            expected_output, duration
        )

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

            # Take spatial RMS per sample, then average over physical time.
            actual_rms = np.sqrt(np.average(actual_profiles**2, axis=1))
            expected_rms = np.sqrt(np.average(expected_profiles**2, axis=1))

            npt.assert_allclose(
                FlucsPostProcessing.avg(actual_rms, actual_time),
                FlucsPostProcessing.avg(expected_rms, expected_time),
                rtol=RTOL,
                atol=ATOL,
                equal_nan=False,
                err_msg=f"Mean spatial RMS of {diagnostic}/{name}",
            )
