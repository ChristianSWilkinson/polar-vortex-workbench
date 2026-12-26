"""Kernel-marginalized PE library log-likelihood for multi-station vortex MCMC.

Instead of picking a single nearest library air (which fails due to nuisance
troposphere/thermosphere layers and creates a jagged likelihood), this module
marginalizes over all rotated library airs whose 37-68 km ducts resemble the
proposed vortex state at each station:

    L_s(theta) = sum_i K(z(a_i), z_s(theta)) * p(y_s | a_i)
                 ------------------------------------------
                 sum_i K(z(a_i), z_s(theta))

where z = tanh((c_ratio - 1) / squash_sigma) focuses resolution across the
open/shut duct boundary (c_ratio ~ 1) while pooling indistinguishable strong
ducts together, and K is weighted by each bearing's share of ocean power.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np

from .model import (
    CORE_PARAM_BOUNDS,
    CORE_PARAM_NAMES,
    CORE_PARAM_PRIOR,
    GAMMA_R,
    StationRayGeometry,
    VortexParams,
)
from .stations import Station


@dataclass
class StationLibraryData:
    """Precomputed library misfits and ducts for one station-hour.

    Attributes
    ----------
    station : Station
        Station metadata.
    lib_c_ratio : np.ndarray, shape (N_lib, 8)
        37-68 km c_ratio (first 2,000 km) for every rotated library air.
    lib_misfit : np.ndarray, shape (N_lib,)
        Acoustic misfit (e.g. plain dB misfit; lower is better) between the
        recorded rose and each rotated library air under the day's sea.
    sea_weights : np.ndarray, shape (8,)
        Share of ocean sound per bearing (bearings below min_sea_share can be
        zeroed out so silent directions do not narrow kernel bandwidth).
    c_ground : np.ndarray, shape () or (8,), optional
        Effective sound speed at the station's ground that day (m/s), per bearing if
        the ground wind is known. Default: the station's mean January temperature.
    """
    station: Station
    lib_c_ratio: np.ndarray
    lib_misfit: np.ndarray
    sea_weights: np.ndarray
    c_ground: Optional[np.ndarray] = None


def squash_c_ratio(c_ratio: np.ndarray, sigma: float = 0.05) -> np.ndarray:
    """Smoothly map c_ratio into (-1, 1) centered at the duct opening c_ratio = 1."""
    return np.tanh((np.asarray(c_ratio, dtype=float) - 1.0) / sigma)


class KernelMarginalizedLikelihood:
    """Multi-station kernel-marginalized log-likelihood ready for `emcee`.

    Parameters
    ----------
    station_data : sequence of StationLibraryData
        Active, reliable stations for the target day/hour.
    acoustic_temp : float
        Temperature T in p(y_s | a_i) ~ exp(-misfit / T). Calibrate via CV so
        the effective number of consistent library airs matches real-record
        ambiguity (~100-1500 airs).
    squash_sigma : float
        Transition width around c_ratio = 1 in tanh((c_ratio - 1) / sigma).
    kernel_bw : float
        Gaussian kernel bandwidth h in squashed duct space (typically 0.25-0.45).
    min_sea_share : float
        Bearings with sea_weights < min_sea_share are masked out of the kernel.
    min_neff : float
        Minimum effective kernel sample size N_eff below which a smooth penalty
        is applied (prevents MCMC walkers from wandering into empty library tails).
    base_params : VortexParams, optional
        Fixed values for the parameters that are not sampled (split_sep, split_asym).
    prior : str
        "weak" (default): the box of CORE_PARAM_BOUNDS and the Gaussian pull of
        CORE_PARAM_PRIOR, set by hand; "flat": the box alone, under which nothing
        holds the jet strength, since strong ducts are pooled together.
    """

    def __init__(
        self,
        station_data: Sequence[StationLibraryData],
        acoustic_temp: float = 1.0,
        squash_sigma: float = 0.05,
        kernel_bw: float = 0.35,
        min_sea_share: float = 0.10,
        min_neff: float = 15.0,
        base_params: Optional[VortexParams] = None,
        prior: str = "weak",
    ):
        self.station_data = list(station_data)
        self.acoustic_temp = float(acoustic_temp)
        self.squash_sigma = float(squash_sigma)
        self.kernel_bw = float(kernel_bw)
        self.min_sea_share = float(min_sea_share)
        self.min_neff = float(min_neff)
        self.base_params = base_params or VortexParams()
        if prior not in ("weak", "flat"):
            raise ValueError(f"prior must be 'weak' or 'flat', got {prior!r}")
        self.prior = prior

        self.geom = StationRayGeometry(stations=[sd.station for sd in self.station_data])
        self._c_ground = np.array([
            np.broadcast_to(
                np.sqrt(GAMMA_R * sd.station.t_ground_jan) if sd.c_ground is None else sd.c_ground, (8,)
            )
            for sd in self.station_data
        ], dtype=float)

        # Precompute squashed library ducts, normalized sea weights, and acoustic weights
        self._lib_z = []
        self._w_bearing = []
        self._acoustic_p = []

        for sd in self.station_data:
            z_lib = squash_c_ratio(sd.lib_c_ratio, self.squash_sigma)
            w = np.where(sd.sea_weights >= self.min_sea_share, sd.sea_weights, 0.0).astype(float)
            w_sum = np.sum(w)
            if w_sum > 0:
                w = w / w_sum
            m = np.asarray(sd.lib_misfit, dtype=float)
            m_shift = m - np.min(m)
            p_ac = np.exp(-m_shift / self.acoustic_temp)
            # Normalize p_ac to mean 1 so log L_s is an O(1) log-likelihood ratio
            p_ac = p_ac / np.mean(p_ac)

            self._lib_z.append(z_lib)
            self._w_bearing.append(w)
            self._acoustic_p.append(p_ac)

    def log_prior(self, theta: Sequence[float]) -> float:
        """Box prior on the 12 core parameters, with a weak Gaussian pull unless prior="flat"."""
        lp = 0.0
        for name, val in zip(CORE_PARAM_NAMES, theta):
            lo, hi = CORE_PARAM_BOUNDS[name]
            if not (lo <= val <= hi):
                return -np.inf
            if self.prior == "weak":
                centre, width = CORE_PARAM_PRIOR[name]
                lp -= 0.5 * ((val - centre) / width) ** 2
        return lp

    def station_log_likelihoods(self, theta: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-station log-likelihood ratio and kernel N_eff."""
        params = self.base_params.with_core_vector(theta)
        pred_cr = self.geom.c_ratio(params, self._c_ground)  # (n_stations, 8)
        pred_z = squash_c_ratio(pred_cr, self.squash_sigma)

        inv_2h2 = 0.5 / (self.kernel_bw ** 2)
        log_ls = np.zeros(len(self.station_data), dtype=float)
        neffs = np.zeros(len(self.station_data), dtype=float)

        for idx in range(len(self.station_data)):
            w = self._w_bearing[idx]
            if np.sum(w) == 0.0:
                continue
            diff = self._lib_z[idx] - pred_z[idx][None, :]  # (N_lib, 8)
            dist2 = np.sum((diff ** 2) * w[None, :], axis=1)
            k_weights = np.exp(-dist2 * inv_2h2)

            k_sum = np.sum(k_weights)
            if k_sum <= 1e-15:
                log_ls[idx] = -50.0
                neffs[idx] = 0.0
                continue

            neff = (k_sum ** 2) / np.sum(k_weights ** 2)
            neffs[idx] = neff

            marg_p = np.dot(k_weights, self._acoustic_p[idx]) / k_sum
            log_l = np.log(max(marg_p, 1e-30))
            if neff < self.min_neff:
                # Smoothly down-weight regions unsupported by the library
                log_l -= 0.5 * ((self.min_neff - neff) / self.min_neff) ** 2
            log_ls[idx] = log_l

        return log_ls, neffs

    def log_likelihood(self, theta: Sequence[float]) -> float:
        log_ls, _ = self.station_log_likelihoods(theta)
        return float(np.sum(log_ls))

    def log_probability(self, theta: Sequence[float]) -> float:
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(theta)
