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

# 3. Sample the 6 core vortex parameters with emcee
ndim, nwalkers = 6, 32
p0_center = PRESETS["winter_climatology"].to_core_vector()
p0 = p0_center + np.array([5.0, 2.0, 15.0, 0.05, 10.0, 5.0]) * np.random.randn(nwalkers, ndim)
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

The code in this repository was written by Gemini Neon at the request of Christian Wilkinson.
