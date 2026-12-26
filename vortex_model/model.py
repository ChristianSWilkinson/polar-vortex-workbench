"""Nonlinear Northern Polar Vortex parameterization & 37-68 km c_ratio evaluator.

This module implements the exact same equations as `docs/index.html` so that
parameters explored interactively in the browser map 1:1 to Python / NumPy
evaluations inside an MCMC loop.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from .stations import NH_STATIONS, Station, BEARINGS_8

GAMMA_R = 1.4 * 287.05  # m^2 s^-2 K^-1 (dry air)
EARTH_RADIUS_KM = 6371.0

# The 6 primary macro parameters intended for MCMC inference
CORE_PARAM_NAMES: Tuple[str, ...] = (
    "jet_strength",   # m/s: >0 westerly winter vortex, <0 reversed easterly
    "disp_lat",       # deg colatitude off North Pole [0, 32]
    "disp_lon",       # deg East [-180, 180]
    "split_amp",      # [0, 1] wave-2 bifurcation strength
    "split_lon",      # deg East [-90, 90] split axis orientation
    "polar_warming",  # K stratopause polar warming anomaly [-20, 60]
)

CORE_PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "jet_strength": (-60.0, 100.0),
    "disp_lat": (0.0, 32.0),
    "disp_lon": (-180.0, 180.0),
    "split_amp": (0.0, 1.0),
    "split_lon": (-90.0, 90.0),
    "polar_warming": (-20.0, 60.0),
}


@dataclass
class VortexParams:
    # Core 6 MCMC parameters
    jet_strength: float = 62.0
    disp_lat: float = 4.0
    disp_lon: float = 20.0
    split_amp: float = 0.0
    split_lon: float = -30.0
    polar_warming: float = 0.0

    # Secondary geometric parameters (held fixed or weakly constrained in MCMC)
    jet_lat: float = 60.0        # deg N (reference jet radius R0 = 90 - jet_lat)
    jet_width: float = 14.0      # deg half-width
    split_sep: float = 18.0      # deg half-separation when split_amp = 1
    split_asym: float = 0.0      # [-0.6, 0.6] daughter-lobe amplitude asymmetry
    anti_amp: float = 12.0       # m/s independent anticyclone (e.g. Aleutian High)
    anti_lat: float = 56.0       # deg N
    anti_lon: float = -170.0     # deg E
    t_ground: float = 280.0      # K reference ground temperature for c_0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "VortexParams":
        valid = {k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_core_vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in CORE_PARAM_NAMES], dtype=float)

    def with_core_vector(self, theta: Sequence[float]) -> "VortexParams":
        if len(theta) != len(CORE_PARAM_NAMES):
            raise ValueError(f"Expected {len(CORE_PARAM_NAMES)} core params, got {len(theta)}")
        d = self.to_dict()
        for name, val in zip(CORE_PARAM_NAMES, theta):
            d[name] = float(val)
        return VortexParams(**d)


PRESETS: Dict[str, VortexParams] = {
    "winter_climatology": VortexParams(
        jet_strength=64.0, disp_lat=3.0, disp_lon=25.0,
        split_amp=0.0, split_lon=-30.0, polar_warming=0.0,
        jet_lat=60.0, jet_width=14.0, anti_amp=12.0, anti_lat=55.0, anti_lon=-170.0,
    ),
    "ssw_jan2021_displacement": VortexParams(
        jet_strength=-28.0, disp_lat=22.0, disp_lon=-20.0,
        split_amp=0.25, split_lon=20.0, polar_warming=38.0,
        jet_lat=62.0, jet_width=15.0, anti_amp=34.0, anti_lat=62.0, anti_lon=110.0,
    ),
    "ssw_wave2_split": VortexParams(
        jet_strength=48.0, disp_lat=4.0, disp_lon=10.0,
        split_amp=0.95, split_lon=-25.0, polar_warming=42.0,
        jet_lat=62.0, jet_width=13.0, split_sep=21.0, split_asym=0.15,
        anti_amp=28.0, anti_lat=66.0, anti_lon=-155.0,
    ),
    "aleutian_high_push": VortexParams(
        jet_strength=58.0, disp_lat=18.0, disp_lon=40.0,
        split_amp=0.15, split_lon=40.0, polar_warming=22.0,
        jet_lat=59.0, jet_width=14.0, anti_amp=46.0, anti_lat=60.0, anti_lon=-165.0,
    ),
    "summer_easterlies": VortexParams(
        jet_strength=-46.0, disp_lat=1.5, disp_lon=0.0,
        split_amp=0.0, split_lon=0.0, polar_warming=24.0,
        jet_lat=56.0, jet_width=16.0, anti_amp=0.0, anti_lat=56.0, anti_lon=-170.0,
    ),
}


def _lobe_velocity_xy(
    x: np.ndarray,
    y: np.ndarray,
    xc: float,
    yc: float,
    v_peak: float,
    r0: float,
    width: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tangential velocity (vx, vy) on the polar plane for one vortex lobe.

    Positive v_peak produces counterclockwise (cyclonic / westerly) flow.
    """
    dx = x - xc
    dy = y - yc
    r = np.hypot(dx, dy)
    r_core = max(4.0, 0.25 * r0)
    r_safe = np.where(r > 1e-6, r, 1.0)
    v_tan = v_peak * np.tanh(r / r_core) * np.exp(-0.5 * ((r - r0) / width) ** 2)
    v_tan = np.where(r > 1e-6, v_tan, 0.0)
    vx = v_tan * (-dy / r_safe)
    vy = v_tan * (dx / r_safe)
    return vx, vy


def evaluate_field(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    params: VortexParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate stratopause (u, v, T) at arbitrary Northern Hemisphere coordinates.

    Parameters
    ----------
    lat_deg, lon_deg : array-like
        Latitude (deg N) and longitude (deg E) of identical broadcastable shapes.
    params : VortexParams
        Nonlinear vortex parameter set.

    Returns
    -------
    u, v, T : np.ndarray
        Eastward wind (m/s), northward wind (m/s), and stratopause temperature (K).
    """
    lat = np.asarray(lat_deg, dtype=float)
    lon = np.asarray(lon_deg, dtype=float)
    colat = 90.0 - lat
    lam = np.deg2rad(lon)

    x = colat * np.cos(lam)
    y = colat * np.sin(lam)

    # Vortex barycenter on polar plane
    dlon = np.deg2rad(params.disp_lon)
    x0 = params.disp_lat * np.cos(dlon)
    y0 = params.disp_lat * np.sin(dlon)

    # Smooth 1-to-2 lobe bifurcation
    s = float(np.clip(params.split_amp, 0.0, 1.0))
    slon = np.deg2rad(params.split_lon)
    sx = s * params.split_sep * np.cos(slon)
    sy = s * params.split_sep * np.sin(slon)

    r0_base = max(8.0, 90.0 - params.jet_lat)
    r0_eff = r0_base * (1.0 - 0.35 * s)
    w_eff = max(5.0, params.jet_width * (1.0 - 0.25 * s))

    w1 = 0.5 * (1.0 + s * params.split_asym)
    w2 = 0.5 * (1.0 - s * params.split_asym)

    vx1, vy1 = _lobe_velocity_xy(x, y, x0 + sx, y0 + sy, params.jet_strength * w1, r0_eff, w_eff)
    vx2, vy2 = _lobe_velocity_xy(x, y, x0 - sx, y0 - sy, params.jet_strength * w2, r0_eff, w_eff)

    # Independent anticyclone (clockwise => negative v_peak)
    a_colat = 90.0 - params.anti_lat
    a_lon = np.deg2rad(params.anti_lon)
    xa = a_colat * np.cos(a_lon)
    ya = a_colat * np.sin(a_lon)
    vxa, vya = _lobe_velocity_xy(x, y, xa, ya, -params.anti_amp, 16.0, 12.0)

    vx = vx1 + vx2 + vxa
    vy = vy1 + vy2 + vya

    # Project polar-plane velocity to meteorological (u: East, v: North)
    sin_l = np.sin(lam)
    cos_l = np.cos(lam)
    u = -vx * sin_l + vy * cos_l
    v = -vx * cos_l - vy * sin_l

    # Stratopause temperature field (K)
    sin_lat = np.sin(np.deg2rad(lat))
    r_anti2 = (x - xa) ** 2 + (y - ya) ** 2
    temp = (
        268.0
        - 18.0 * (sin_lat ** 2)
        + params.polar_warming * np.exp(-0.5 * (colat / 28.0) ** 2)
        + 0.25 * params.anti_amp * np.exp(-0.5 * r_anti2 / (20.0 ** 2))
    )
    return u, v, temp


def _destination_point(
    lat_deg: float,
    lon_deg: float,
    bearing_deg: float,
    dist_km: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spherical geodesic points & local forward bearings from a station.

    Returns (lat_pts_deg, lon_pts_deg, local_arrival_bearing_deg) where
    `local_arrival_bearing_deg` is the bearing pointing toward the source along
    the ray (so sound propagates along `local_arrival_bearing_deg + 180`).
    """
    phi1 = np.deg2rad(lat_deg)
    lam1 = np.deg2rad(lon_deg)
    brng = np.deg2rad(bearing_deg)
    delta = np.asarray(dist_km, dtype=float) / EARTH_RADIUS_KM

    sin_phi1, cos_phi1 = np.sin(phi1), np.cos(phi1)
    sin_d, cos_d = np.sin(delta), np.cos(delta)

    sin_phi2 = sin_phi1 * cos_d + cos_phi1 * sin_d * np.cos(brng)
    phi2 = np.arcsin(np.clip(sin_phi2, -1.0, 1.0))

    y = np.sin(brng) * sin_d * cos_phi1
    x = cos_d - sin_phi1 * np.sin(phi2)
    lam2 = lam1 + np.arctan2(y, x)

    # Local tangent direction continuing away from station (station -> source)
    # Forward azimuth at point 2 is reverse of azimuth from point 2 back to point 1
    dlam = lam1 - lam2
    back_y = np.sin(dlam) * cos_phi1
    back_x = np.cos(phi2) * sin_phi1 - np.sin(phi2) * cos_phi1 * np.cos(dlam)
    az_to_station = np.arctan2(back_y, back_x)  # sound propagation direction!

    lat2_deg = np.rad2deg(phi2)
    lon2_deg = ((np.rad2deg(lam2) + 180.0) % 360.0) - 180.0
    prop_bearing_deg = (np.rad2deg(az_to_station) + 360.0) % 360.0
    return lat2_deg, lon2_deg, prop_bearing_deg


class StationRayGeometry:
    """Precomputed spherical ray sampling geometry for fast MCMC evaluation.

    Precomputing the (n_stations, n_bearings, n_steps) geodesic coordinates once
    makes each MCMC log-likelihood call a pure vectorized NumPy array operation.
    """

    def __init__(
        self,
        stations: Sequence[Station] = NH_STATIONS,
        bearings_deg: Sequence[float] = BEARINGS_8,
        distances_km: Sequence[float] = (250.0, 500.0, 750.0, 1000.0, 1250.0, 1500.0, 1750.0, 2000.0),
    ):
        self.stations = list(stations)
        self.bearings_deg = np.asarray(bearings_deg, dtype=float)
        self.distances_km = np.asarray(distances_km, dtype=float)

        ns = len(self.stations)
        nb = len(self.bearings_deg)
        nd = len(self.distances_km)

        self.lat = np.empty((ns, nb, nd), dtype=float)
        self.lon = np.empty((ns, nb, nd), dtype=float)
        self.prop_sin = np.empty((ns, nb, nd), dtype=float)
        self.prop_cos = np.empty((ns, nb, nd), dtype=float)

        for i, st in enumerate(self.stations):
            for j, b in enumerate(self.bearings_deg):
                lt, ln, prop_brng = _destination_point(st.lat, st.lon, b, self.distances_km)
                self.lat[i, j, :] = lt
                self.lon[i, j, :] = ln
                rad = np.deg2rad(prop_brng)
                self.prop_sin[i, j, :] = np.sin(rad)
                self.prop_cos[i, j, :] = np.cos(rad)

    def c_ratio(self, params: VortexParams) -> np.ndarray:
        """Compute path-averaged 37-68 km c_ratio over the first 2,000 km.

        Returns
        -------
        np.ndarray of shape (n_stations, n_bearings)
        """
        u, v, temp = evaluate_field(self.lat, self.lon, params)
        c_t = np.sqrt(GAMMA_R * np.maximum(temp, 150.0))
        c_0 = np.sqrt(GAMMA_R * params.t_ground)
        w_along = u * self.prop_sin + v * self.prop_cos
        c_eff = c_t + w_along
        return np.mean(c_eff / c_0, axis=-1)


def evaluate_stations(
    params: VortexParams,
    stations: Sequence[Station] = NH_STATIONS,
    bearings_deg: Sequence[float] = BEARINGS_8,
) -> Dict[str, np.ndarray]:
    """Convenience wrapper returning {station_code: c_ratio_array(8,)}."""
    geom = StationRayGeometry(stations=stations, bearings_deg=bearings_deg)
    cr = geom.c_ratio(params)
    return {st.code: cr[i] for i, st in enumerate(stations)}
