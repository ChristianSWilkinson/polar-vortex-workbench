import numpy as np
from vortex_model import (
    NH_STATIONS,
    PRESETS,
    VortexParams,
    StationRayGeometry,
    StationLibraryData,
    KernelMarginalizedLikelihood,
    evaluate_stations,
)


def test_winter_vs_ssw_duct_reversal():
    winter = evaluate_stations(PRESETS["winter_climatology"])
    ssw = evaluate_stations(PRESETS["ssw_jan2021_displacement"])

    # In climatological winter at I37NO / I26DE, West (index 6) should exceed East (index 2)
    assert winter["I26DE"][6] > 1.0
    assert winter["I26DE"][2] < 1.0

    # Under reversed SSW conditions, East ducts open and West ducts weaken/shut
    assert ssw["I37NO"][2] > winter["I37NO"][2]
    assert ssw["I37NO"][6] < winter["I37NO"][6]


def test_split_continuity():
    p0 = VortexParams(jet_strength=55.0, disp_lat=5.0, disp_lon=10.0, split_amp=0.0)
    p1 = VortexParams(jet_strength=55.0, disp_lat=5.0, disp_lon=10.0, split_amp=1e-4)
    geom = StationRayGeometry()
    diff = np.max(np.abs(geom.c_ratio(p0) - geom.c_ratio(p1)))
    assert diff < 1e-3


def test_kernel_marginalized_likelihood_peaks_at_truth():
    rng = np.random.default_rng(42)
    reliable = [s for s in NH_STATIONS if s.follows_vortex]
    geom = StationRayGeometry(stations=reliable)

    truth = PRESETS["ssw_jan2021_displacement"]
    winter = PRESETS["winter_climatology"]
    true_cr = geom.c_ratio(truth)  # (ns, 8)

    # Synthetic PE library of 600 airs with realistic c_ratio spread
    n_lib = 600
    station_data = []
    for idx, st in enumerate(reliable):
        lib_cr = rng.uniform(0.80, 1.22, size=(n_lib, 8))
        # Inject a subset of airs near the true stratospheric ducts plus nuisance scatter
        lib_cr[:40] = true_cr[idx] + rng.normal(0.0, 0.03, size=(40, 8))
        # Synthetic misfit correlates with duct match + large nuisance noise
        duct_err = np.mean((np.tanh((lib_cr - 1.0) / 0.05) - np.tanh((true_cr[idx] - 1.0) / 0.05)) ** 2, axis=1)
        misfit = 3.0 * duct_err + rng.normal(0.0, 0.35, size=n_lib)
        misfit = np.maximum(0.05, misfit)
        sea_w = np.array([0.15, 0.15, 0.15, 0.05, 0.05, 0.05, 0.25, 0.15])
        station_data.append(StationLibraryData(st, lib_cr, misfit, sea_w))

    lik = KernelMarginalizedLikelihood(
        station_data=station_data,
        acoustic_temp=0.4,
        squash_sigma=0.05,
        kernel_bw=0.35,
        base_params=truth,
    )

    ll_truth = lik.log_probability(truth.to_core_vector())
    ll_winter = lik.log_probability(winter.to_core_vector())
    assert np.isfinite(ll_truth)
    assert ll_truth > ll_winter + 2.0


if __name__ == "__main__":
    test_winter_vs_ssw_duct_reversal()
    test_split_continuity()
    test_kernel_marginalized_likelihood_peaks_at_truth()
    print("All tests passed!")
