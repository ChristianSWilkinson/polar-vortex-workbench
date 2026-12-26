import numpy as np
from vortex_model import (
    NH_STATIONS,
    PRESETS,
    VortexParams,
    StationRayGeometry,
    StationLibraryData,
    KernelMarginalizedLikelihood,
    evaluate_stations,
    january_ground_speed,
    ground_speed_from_field,
    CORE_PARAM_NAMES,
    CORE_PARAM_BOUNDS,
    CORE_PARAM_PRIOR,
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


def test_state_vector_round_trip():
    geom = StationRayGeometry()
    assert len(CORE_PARAM_NAMES) == 12 and set(CORE_PARAM_NAMES) == set(CORE_PARAM_BOUNDS) == set(CORE_PARAM_PRIOR)
    for name, p in PRESETS.items():
        q = p.with_core_vector(p.to_core_vector())
        assert np.allclose(geom.c_ratio(p), geom.c_ratio(q), atol=1e-9), name
        for k, v in zip(CORE_PARAM_NAMES, p.to_core_vector()):
            assert CORE_PARAM_BOUNDS[k][0] <= v <= CORE_PARAM_BOUNDS[k][1], (name, k)


def test_split_axis_and_its_opposite_are_the_same():
    geom = StationRayGeometry()
    theta = PRESETS["ssw_wave2_split"].to_core_vector()
    other = theta.copy()
    other[3:5] *= -1
    base = VortexParams()
    assert np.allclose(geom.c_ratio(base.with_core_vector(theta)), geom.c_ratio(base.with_core_vector(other)))


def test_ground_speed_and_level():
    geom = StationRayGeometry()
    p = PRESETS["winter_climatology"]
    default = geom.c_ratio(p)
    same = geom.c_ratio(p, np.full(len(NH_STATIONS), np.sqrt(1.4 * 287.05 * p.t_ground)))
    assert np.allclose(default, same)
    # A colder ground raises c_ratio: Greenland and Mongolia by about 0.04
    january = geom.c_ratio(p, january_ground_speed())
    for i, st in enumerate(NH_STATIONS):
        assert np.allclose(january[i] / default[i], np.sqrt(p.t_ground / st.t_ground_jan))
    d = p.to_dict()
    d["level"] = 0.03
    assert np.allclose(geom.c_ratio(VortexParams(**d)), default + 0.03)


def test_ground_field():
    lat = np.arange(90.0, -91.0, -2.0)  # north to south, as many models store it
    lon = np.arange(0.0, 360.0, 2.5)
    la, lo = np.meshgrid(lat, np.deg2rad(lon), indexing="ij")
    temp = 250.0 + 0.4 * (90.0 - la) + 5.0 * np.cos(lo)
    s_lat = np.array([s.lat for s in NH_STATIONS])
    s_lon = np.deg2rad([s.lon for s in NH_STATIONS])
    expected = np.sqrt(1.4 * 287.05 * (250.0 + 0.4 * (90.0 - s_lat) + 5.0 * np.cos(s_lon)))
    c = ground_speed_from_field(lat, lon, temp)
    assert c.shape == (16, 8) and np.allclose(c, expected[:, None], atol=0.01)
    # The same field stored as -180..180, south to north, with the last meridian repeated
    order = np.argsort((lon + 180.0) % 360.0)
    lon2 = np.r_[((lon + 180.0) % 360.0 - 180.0)[order], 180.0]
    temp2 = temp[::-1][:, np.r_[order, order[0]]]
    assert np.allclose(ground_speed_from_field(lat[::-1], lon2, temp2), c)
    # A westerly slows the sound arriving from the east and speeds up that from the west
    w = ground_speed_from_field(lat, lon, temp, u=np.full_like(temp, 5.0), v=np.zeros_like(temp))
    assert np.allclose(w[:, 2], c[:, 2] - 5.0) and np.allclose(w[:, 6], c[:, 6] + 5.0)
    # It goes straight into the model
    p = PRESETS["winter_climatology"]
    geom = StationRayGeometry()
    assert np.allclose(geom.c_ratio(p, w) * w, geom.c_ratio(p) * np.sqrt(1.4 * 287.05 * p.t_ground))


def test_kernel_marginalized_likelihood_peaks_at_truth():
    rng = np.random.default_rng(42)
    reliable = [s for s in NH_STATIONS if s.follows_vortex]
    geom = StationRayGeometry(stations=reliable)

    truth = PRESETS["ssw_jan2021_displacement"]
    winter = PRESETS["winter_climatology"]
    true_cr = geom.c_ratio(truth, january_ground_speed(reliable))  # (ns, 8)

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
    test_state_vector_round_trip()
    test_split_axis_and_its_opposite_are_the_same()
    test_ground_speed_and_level()
    test_ground_field()
    test_kernel_marginalized_likelihood_peaks_at_truth()
    print("All tests passed!")
