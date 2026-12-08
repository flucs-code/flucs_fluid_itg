"""
Mean scalar diagnostics and profile amplitudes in ITG turbulence.
"""

import pathlib as pl

import numpy as np
import numpy.testing as npt
import pytest
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from netCDF4 import Dataset

TRANSIENT_TIME = 5000.0

################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("precision", ("single",))
def test_mean_heatflux_free_energy_and_profiles(
    tmp_path, precision, tolerances
):
    """
    Reproduce scalar means and profile amplitudes after the initial transient.
    """
    reference_dir = pl.Path(__file__).parent / "ivanov2020_baseline"
    rtol, atol = tolerances

    # Run the original single-precision input in an empty directory.
    with (
        (tmp_path / "output.log").open("x", encoding="utf-8") as log_file,
        FlucsLogHandler(log_file, keep_stdout=True),
    ):
        with create_test_system(reference_dir / "input.toml", tmp_path) as (
            flucs_input,
            solver,
            _,
        ):
            final_time = flucs_input["time.tfinal"]
            solver.run()

    # Compare means over the same physical-time interval in both runs.
    with (
        Dataset(tmp_path / "output.0d.nc") as actual,
        Dataset(reference_dir / "output.0d.nc") as expected,
    ):
        actual_output = actual.groups["0"]
        expected_output = expected.groups["0"]
        actual_time = actual_output["time"][:]
        expected_time = expected_output["time"][:]

        # Require both outputs to cover the complete sampling period.
        assert actual_time[0] <= TRANSIENT_TIME < final_time <= actual_time[-1]
        assert (
            expected_time[0] <= TRANSIENT_TIME < final_time <= expected_time[-1]
        )

        # Select saved samples within the same time bounds.
        actual_mask = (actual_time >= TRANSIENT_TIME) & (
            actual_time <= final_time
        )
        expected_mask = (expected_time >= TRANSIENT_TIME) & (
            expected_time <= final_time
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
            actual_mean = np.average(actual_values[actual_mask])
            expected_mean = np.average(expected_values[expected_mask])

            # Scale the absolute tolerance by the reference diagnostic.
            diagnostic_atol = atol * np.max(
                np.abs(expected_values[expected_mask])
            )
            npt.assert_allclose(
                actual_mean,
                expected_mean,
                rtol=rtol,
                atol=diagnostic_atol,
                equal_nan=False,
                err_msg=f"Mean {diagnostic}/{name}",
            )

    # Compare profile amplitudes without fixing the position of zonal flows.
    with (
        Dataset(tmp_path / "output.1d.nc") as actual,
        Dataset(reference_dir / "output.1d.nc") as expected,
    ):
        actual_output = actual.groups["0"]
        expected_output = expected.groups["0"]
        actual_time = actual_output["time"][:]
        expected_time = expected_output["time"][:]

        # The less frequent profile output must cover the same sampling period.
        assert actual_time[0] <= TRANSIENT_TIME < final_time <= actual_time[-1]
        assert (
            expected_time[0] <= TRANSIENT_TIME < final_time <= expected_time[-1]
        )
        actual_mask = (actual_time >= TRANSIENT_TIME) & (
            actual_time <= final_time
        )
        expected_mask = (expected_time >= TRANSIENT_TIME) & (
            expected_time <= final_time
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

            # Scale the absolute tolerance by the reference profile amplitude.
            diagnostic_atol = atol * np.max(expected_rms)
            npt.assert_allclose(
                np.average(actual_rms),
                np.average(expected_rms),
                rtol=rtol,
                atol=diagnostic_atol,
                equal_nan=False,
                err_msg=f"Mean spatial RMS of {diagnostic}/{name}",
            )
