# Polar Vortex Workbench & Kernel-Marginalized MCMC

Interactive Northern Polar Vortex simulator (served as a zero-dependency GitHub Pages site from `docs/index.html`) paired 1:1 with a vectorized NumPy implementation (`vortex_model/`) for multi-station infrasound ducting inference using a pre-marched PE library.

## Repository Layout

```text
polar-vortex-workbench/
├── docs/
│   ├── .nojekyll          # Bypass Jekyll so static assets serve directly
│   └── index.html         # Interactive GitHub Pages workbench (works offline too)
├── vortex_model/
│   ├── __init__.py
│   ├── stations.py        # 16 NH CTBTO IMS stations + vortex-tracking flags
│   ├── model.py           # Exact 1:1 NumPy port of the JS nonlinear vortex & c_ratio model
│   └── likelihood.py      # Kernel-marginalized PE library log-likelihood for emcee
├── tests/
│   └── test_model.py      # Unit tests + synthetic multi-station likelihood check
└── pyproject.toml
```

## The state: 12 numbers

| in the sampler (`CORE_PARAM_NAMES`) | what it is | on the page |
|---|---|---|
| `jet_strength` | wind of the polar jet, m/s, positive westerly | same |
| `disp_x`, `disp_y` | where the vortex's centre sits, degrees from the pole towards 0°E and 90°E | centre's distance and longitude |
| `split_x`, `split_y` | half the distance between the two halves, and its direction | split amount and axis |
| `polar_warming` | temperature change of the polar stratosphere, K | same |
| `level` | one offset added to every c_ratio | same |
| `jet_lat`, `jet_width` | the jet's latitude and half-width, degrees | same |
| `anti_amp`, `anti_x`, `anti_y` | the anticyclone beside the vortex: its wind and its centre | wind, latitude, longitude |

Positions are x-y pairs rather than angles, so a sampler never meets the jump at 180°. `VortexParams` keeps the readable
form; `to_core_vector()` and `with_core_vector()` convert.

**The ground is an input, not a parameter.** c_ratio divides by the effective sound speed at the ground, which differs
between stations. Pass it as `c_ground`, shape `(n_stations,)` or `(n_stations, 8)` to include the ground wind. By default
the likelihood takes each station's January mean temperature (`january_ground_speed()`). Better, and needed in other months:
build it from a weather model's ground field for the day, temperature and, if you have it, wind.

```python
from vortex_model import ground_speed_from_field
# lat, lon: the model's grid; t, u, v: its lowest level, shape (n_lat, n_lon); u and v are optional
c_ground = ground_speed_from_field(lat, lon, t, u, v)   # (16, 8), stations in the order of NH_STATIONS
```

Row `c_ground[i]` goes to the i-th station's `StationLibraryData`, the whole array to `StationRayGeometry.c_ratio`.

**Why 12.** Each version was fitted to the ducts of two weather models (JAWARA and WACCM) at 15 stations and judged at the
station left out, for 8 stations in turn, in January 2021. No infrasound record was used. Error in c_ratio:

| version | 1-7 January (the warming) | later in January |
|---|---|---|
| the usual air | 0.168 | 0.107 |
| 6 numbers, 280 K ground everywhere | 0.097 | 0.076 |
| 6 numbers, real ground | 0.094 | 0.080 |
| + a free anticyclone (9 numbers) | 0.071 | 0.072 |
| + jet latitude, width and level (12 numbers) | 0.067 | 0.058 |
| the same 12 numbers with wider limits (now) | 0.062 | 0.057 |

"Real ground", and every row below it, uses the day's ground temperature and wind. The last row by choice of ground:

| ground | 1-7 January | later in January |
|---|---|---|
| January mean temperatures (the default) | 0.068 | 0.064 |
| the day's temperature field | 0.069 | 0.061 |
| the day's temperature and wind fields | 0.062 | 0.057 |

These use the same ground as the judge, so they are a best case. The two weather models differ from each other by 0.047.

**Limits.** During the warming, quite different states can draw nearly the same ducts, so expect a posterior with several
peaks. The kernel likelihood tells an open duct from a shut one, but hardly tells a strong duct from a very strong one.
The limits (`CORE_PARAM_BOUNDS`) reach a little beyond what the two weather models needed on 10 days of 2021: jet strength
up to 150 m/s, jet latitude down to 30°N, split up to 35° along each axis, anticyclone wind up to 110 m/s.
The weak prior (`CORE_PARAM_PRIOR`) was set by hand, not measured; `prior="flat"` keeps only the bounds.

## 1. Push to GitHub & Enable GitHub Pages

```bash
cd polar-vortex-workbench
git init -b main
git add .
git commit -m "Initial polar vortex workbench and kernel likelihood module"

# Option A: GitHub CLI (creates repo and pushes in one step)
gh repo create polar-vortex-workbench --public --source=. --remote=origin --push

# Option B: Existing empty repo on GitHub
# git remote add origin https://github.com/<your-username>/polar-vortex-workbench.git
# git push -u origin main
```

Then enable GitHub Pages:
1. Open the repository on GitHub -> **Settings** -> **Pages**.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
3. Select branch **`main`** and folder **`/docs`**, then click **Save**.
4. Your interactive workbench will be live at `https://<your-username>.github.io/polar-vortex-workbench/`.

*(Note: `docs/index.html` has zero external dependencies, so you can also open it directly in a browser on an air-gapped workstation.)*

## 2. Merge or Install into Your Existing Codebase

Install in editable mode inside your existing Python environment:

```bash
pip install -e /path/to/polar-vortex-workbench
```

Or pull it into an existing repo as a Git subtree / submodule so both stay in sync.

## 3. Quick Start with `emcee`

```python
import numpy as np
import emcee
from vortex_model import (
    NH_STATIONS,
    PRESETS,
    StationLibraryData,
    KernelMarginalizedLikelihood,
)

# 1. Build StationLibraryData for each reliable active station on the target day
#    lib_c_ratio: shape (N_lib, 8)  -- 37-68 km c_ratio (first 2,000 km) for rotated library airs
#    lib_misfit:  shape (N_lib,)    -- plain acoustic misfit vs. recorded rose under today's sea
#    sea_weights: shape (8,)        -- share of ocean power per bearing
#    c_ground (optional): the day's effective sound speed at the ground, m/s
station_data = [
    StationLibraryData(st, lib_c_ratio[st.code], lib_misfit[st.code], sea_weights[st.code])
    for st in NH_STATIONS if st.follows_vortex
]

# 2. Wrap in the kernel-marginalized log-likelihood (zero PE inside the loop)
lik = KernelMarginalizedLikelihood(
    station_data=station_data,
    acoustic_temp=1.0,   # tune via CV so N_eff of consistent airs ~ 100-1400
    squash_sigma=0.05,   # transition width around c_ratio = 1
    kernel_bw=0.35,      # kernel width in squashed duct space
)

# 3. Sample the 12 numbers with emcee
ndim, nwalkers = 12, 48
p0_center = PRESETS["winter_climatology"].to_core_vector()
p0 = p0_center + np.array([10, 4, 4, 3, 3, 8, 0.02, 3, 2, 8, 8, 8]) * np.random.randn(nwalkers, ndim)
# Clip initial walkers inside prior bounds
from vortex_model import CORE_PARAM_NAMES, CORE_PARAM_BOUNDS
for j, name in enumerate(CORE_PARAM_NAMES):
    lo, hi = CORE_PARAM_BOUNDS[name]
    p0[:, j] = np.clip(p0[:, j], lo + 1e-3, hi - 1e-3)

sampler = emcee.EnsembleSampler(nwalkers, ndim, lik.log_probability)
sampler.run_mcmc(p0, 2000, progress=True)
```

You can copy the posterior median `VortexParams.to_dict()` JSON straight into the **Python / MCMC Bridge** box in `docs/index.html` to inspect the retrieved vortex visually.

## Authorship

The code in this repository was written by Gemini Neon at the request of Christian Wilkinson. Version 0.2 (the 12 numbers,
the ground as an input) was written with Claude.
