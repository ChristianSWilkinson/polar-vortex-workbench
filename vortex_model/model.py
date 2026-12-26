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

# The 12 parameters of the state vector. Positions are x-y offsets from the pole
# in degrees of colatitude (x towards 0 E, y towards 90 E), so that no angle wraps
# while a sampler or an optimizer moves. VortexParams keeps the readable polar form.
CORE_PARAM_NAMES: Tuple[str, ...] = (
    "jet_strength",   # m/s: >0 westerly winter vortex, <0 reversed easterly
    "disp_x",         # deg, vortex centre off the pole, towards 0 E
    "disp_y",         # deg, vortex centre off the pole, towards 90 E
    "split_x",        # deg, half the distance between the two lobes, towards 0 E
    "split_y",        # deg, the same towards 90 E; (-x, -y) is the same split
    "polar_warming",  # K, temperature bump centred on the pole
    "level",          # c_ratio added everywhere
    "jet_lat",        # deg N, jet radius R0 = 90 - jet_lat
    "jet_width",      # deg half-width
    "anti_amp",       # m/s, wind of the anticyclone beside the vortex
    "anti_x",         # deg, anticyclone centre off the pole, towards 0 E
    "anti_y",         # deg, anticyclone centre off the pole, towards 90 E
)

# Strength, split, jet latitude and anticyclone wind reach a little beyond what two weather
# models (JAWARA, WACCM) needed when projected on the 12 numbers, 10 days of 2021.
CORE_PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "jet_strength": (-60.0, 150.0),
    "disp_x": (-32.0, 32.0),
    "disp_y": (-32.0, 32.0),
    "split_x": (-35.0, 35.0),
    "split_y": (-35.0, 35.0),
    "polar_warming": (-60.0, 60.0),
    "level": (-0.2, 0.2),
    "jet_lat": (30.0, 74.0),
    "jet_width": (8.0, 28.0),
    "anti_amp": (0.0, 110.0),
    "anti_x": (-55.0, 55.0),
    "anti_y": (-55.0, 55.0),
}

# Weak Gaussian pull (centre, width) used by the likelihood unless prior="flat".
# Set by hand around an ordinary winter: replace by values learnt from other winters.
CORE_PARAM_PRIOR: Dict[str, Tuple[float, float]] = {
    "jet_strength": (45.0, 40.0),
    "disp_x": (0.0, 12.0),
    "disp_y": (0.0, 12.0),
    "split_x": (0.0, 10.0),
    "split_y": (0.0, 10.0),
    "polar_warming": (0.0, 25.0),
    "level": (0.0, 0.05),
    "jet_lat": (60.0, 8.0),
    "jet_width": (14.0, 5.0),
    "anti_amp": (12.0, 20.0),
    "anti_x": (-33.0, 20.0),
    "anti_y": (-6.0, 20.0),
}


def _to_xy(radius_deg: float, lon_deg: float) -> Tuple[float, float]:
    lam = np.deg2rad(lon_deg)
    return float(radius_deg * np.cos(lam)), float(radius_deg * np.sin(lam))


def _from_xy(x: float, y: float) -> Tuple[float, float]:
    return float(np.hypot(x, y)), float(np.rad2deg(np.arctan2(y, x)))


@dataclass
class VortexParams:
    # Vortex: strength, position, split, warming (polar form of the state vector)
    jet_strength: float = 62.0
    disp_lat: float = 4.0
    disp_lon: float = 20.0
    split_amp: float = 0.0
    split_lon: float = -30.0
    polar_warming: float = 0.0

    level: float = 0.0           # c_ratio added everywhere

    # Jet geometry and the anticyclone, also part of the state vector
    jet_lat: float = 60.0        # deg N (reference jet radius R0 = 90 - jet_lat)
    jet_width: float = 14.0      # deg half-width
    anti_amp: float = 12.0       # m/s independent anticyclone (e.g. Aleutian High)
    anti_lat: float = 56.0       # deg N
    anti_lon: float = -170.0     # deg E

    # Held fixed
    split_sep: float = 18.0      # deg half-separation when split_amp = 1
    split_asym: float = 0.0      # [-0.6, 0.6] daughter-lobe amplitude asymmetry
    t_ground: float = 280.0      # K, only used where no ground sound speed is given

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "VortexParams":
        valid = {k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_core_vector(self) -> np.ndarray:
        """The 12 numbers of CORE_PARAM_NAMES (positions as x-y offsets)."""
        dx, dy = _to_xy(self.disp_lat, self.disp_lon)
        sx, sy = _to_xy(self.split_amp * self.split_sep, self.split_lon)
        ax, ay = _to_xy(90.0 - self.anti_lat, self.anti_lon)
        return np.array([
            self.jet_strength, dx, dy, sx, sy, self.polar_warming, self.level,
            self.jet_lat, self.jet_width, self.anti_amp, ax, ay,
        ], dtype=float)

    def with_core_vector(self, theta: Sequence[float]) -> "VortexParams":
        if len(theta) != len(CORE_PARAM_NAMES):
            raise ValueError(f"Expected {len(CORE_PARAM_NAMES)} core params, got {len(theta)}")
        t = dict(zip(CORE_PARAM_NAMES, (float(v) for v in theta)))
        d = self.to_dict()
        for name in ("jet_strength", "polar_warming", "level", "jet_lat", "jet_width", "anti_amp"):
            d[name] = t[name]
        d["disp_lat"], d["disp_lon"] = _from_xy(t["disp_x"], t["disp_y"])
        half, axis = _from_xy(t["split_x"], t["split_y"])
        if d["split_asym"] == 0.0:  # equal lobes: an axis and its opposite are the same
            axis = (axis + 90.0) % 180.0 - 90.0
        d["split_amp"] = min(1.0, half / d["split_sep"])
        d["split_sep"] = max(d["split_sep"], half)
        d["split_lon"] = axis
        colat, d["anti_lon"] = _from_xy(t["anti_x"], t["anti_y"])
        d["anti_lat"] = 90.0 - colat
        return VortexParams(**d)


PRESETS: Dict[str, VortexParams] = {
    "winter_climatology": VortexParams(
        jet_strength=64.0, disp_lat=3.0, disp_lon=25.0,
        split_amp=0.0, split_lon=-30.0, polar_warming=0.0,
        jet_lat=60.0, jet_width=14.0, anti_amp=12.0, anti_lat=55.0, anti_lon=-170.0,
    ),
    # Fitted to the ducts of two weather models (JAWARA, WACCM) at the 16 stations,
    # 5 January 2021, 12 UT. Another state fits about as well: not a unique answer.
    "ssw_jan2021_displacement": VortexParams(
        jet_strength=80.0, disp_lat=31.0, disp_lon=10.0,
        split_amp=0.68, split_lon=2.0, polar_warming=0.0, level=0.05,
        jet_lat=51.0, jet_width=8.0, anti_amp=57.0, anti_lat=80.0, anti_lon=171.0,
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

    def c_ratio(self, params: VortexParams, c_ground: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute path-averaged 37-68 km c_ratio over the first 2,000 km.

        Parameters
        ----------
        params : VortexParams
        c_ground : array, optional
            Effective sound speed at the ground (m/s), the known denominator of c_ratio:
            shape (n_stations,), or (n_stations, n_bearings) when the ground wind along
            each bearing is known. Use the day's own values where they exist
            (`ground_speed_from_field`), else `january_ground_speed`. Without it, params.t_ground is used everywhere.

        Returns
        -------
        np.ndarray of shape (n_stations, n_bearings)
        """
        u, v, temp = evaluate_field(self.lat, self.lon, params)
        c_t = np.sqrt(GAMMA_R * np.maximum(temp, 150.0))
        w_along = u * self.prop_sin + v * self.prop_cos
        c_eff = np.mean(c_t + w_along, axis=-1)
        if c_ground is None:
            c_0 = np.sqrt(GAMMA_R * params.t_ground)
        else:
            c_0 = np.asarray(c_ground, dtype=float)
            if c_0.ndim == 1:
                c_0 = c_0[:, None]
        return c_eff / c_0 + params.level


def january_ground_speed(stations: Sequence[Station] = NH_STATIONS) -> np.ndarray:
    """Sound speed (m/s) at each station's mean January ground temperature."""
    return np.sqrt(GAMMA_R * np.array([st.t_ground_jan for st in stations], dtype=float))


def ground_speed_from_field(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    temperature: np.ndarray,
    u: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    stations: Sequence[Station] = NH_STATIONS,
    bearings_deg: Sequence[float] = BEARINGS_8,
) -> np.ndarray:
    """Effective sound speed (m/s) at each station's ground from a weather model's ground field.

    Parameters
    ----------
    lat_deg, lon_deg : 1-D arrays
        The field's grid, in any order; longitudes as 0..360 or -180..180, around the globe.
    temperature : array, shape (n_lat, n_lon)
        Air temperature at the ground (K), for instance the model's lowest level.
    u, v : arrays, shape (n_lat, n_lon), optional
        Eastward and northward wind at the ground (m/s). Give both or neither.

    Returns
    -------
    np.ndarray of shape (n_stations, n_bearings), ready for the `c_ground` of
    `StationRayGeometry.c_ratio`; row i for the i-th station's `StationLibraryData`.
    Sound arrives from the bearing, so a wind blowing towards it lowers the speed.
    """
    if (u is None) != (v is None):
        raise ValueError("give both u and v, or neither")
    lat = np.asarray(lat_deg, dtype=float)
    lon = np.asarray(lon_deg, dtype=float) % 360.0
    i_lat = np.argsort(lat)
    lon, i_lon = np.unique(lon, return_index=True)  # sorted, a repeated meridian dropped
    lat = lat[i_lat]
    s_lat = np.array([st.lat for st in stations], dtype=float)
    s_lon = np.array([st.lon for st in stations], dtype=float) % 360.0
    if s_lat.min() < lat[0] or s_lat.max() > lat[-1]:
        raise ValueError(f"the field covers {lat[0]:.1f} to {lat[-1]:.1f} deg N, not every station")

    j = np.clip(np.searchsorted(lat, s_lat) - 1, 0, len(lat) - 2)
    a = (s_lat - lat[j]) / (lat[j + 1] - lat[j])
    k = np.searchsorted(lon, s_lon, side="right") - 1  # -1 is the last meridian, across 0 deg
    k1 = (k + 1) % len(lon)
    b = ((s_lon - lon[k]) % 360.0) / ((lon[k1] - lon[k]) % 360.0)

    def at_stations(field: np.ndarray) -> np.ndarray:
        f = np.asarray(field, dtype=float)
        if f.shape != (len(i_lat), np.size(lon_deg)):
            raise ValueError(f"expected a field of shape {(len(i_lat), np.size(lon_deg))}, got {f.shape}")
        f = f[i_lat][:, i_lon]
        return (1 - a) * ((1 - b) * f[j, k] + b * f[j, k1]) + a * ((1 - b) * f[j + 1, k] + b * f[j + 1, k1])

    speed = np.sqrt(GAMMA_R * at_stations(temperature))[:, None]
    brng = np.deg2rad(np.asarray(bearings_deg, dtype=float))[None, :]
    if u is None:
        return speed * np.ones_like(brng)
    return speed - at_stations(u)[:, None] * np.sin(brng) - at_stations(v)[:, None] * np.cos(brng)


def evaluate_stations(
    params: VortexParams,
    stations: Sequence[Station] = NH_STATIONS,
    bearings_deg: Sequence[float] = BEARINGS_8,
    c_ground: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Convenience wrapper returning {station_code: c_ratio_array(8,)}."""
    geom = StationRayGeometry(stations=stations, bearings_deg=bearings_deg)
    cr = geom.c_ratio(params, c_ground)
    return {st.code: cr[i] for i, st in enumerate(stations)}
