# cj.studio.osm.dnet

English · [简体中文](README.zh-CN.md)

**Version 0.2 (c37)** · An event-driven neural-field simulation engine for the Self-Manifestation project.

This repository ports the `net_red3` network model to an event-driven C kernel and retains the Python interface, reference model, and historical kernels. Its scope is to reduce the computational cost of neural-field experiments. Self-manifesting circuits and perceptual experience lie outside the results established by this release.

Research context: [On Self-Manifestation — Official Research Website](https://carocean.github.io/) · [自显论研究门户](https://carocean.github.io/zh/).

## What's new in 0.2 (c37)

- **Faster neuron updates.** c37 uses glibc libmvec to vectorize the exp/log calculations for `Bn`, `EX`, and `CA`. The original cjm2-v26 upgrade report records **73.2 s → 50.6 s (1.45×)** for 20 simulated seconds on a snapshot with 2,304 neurons and 65,502 connections, with matching spike hashes and `wX` sums.
- **More field controls.** The upgrade includes intent-share gating and presynaptic normalization (c29–c30), mismatch gating and mismatch-driven gaze (c33–c34), baseline-subtracted activity for flow-dependent strengthening (c35), and configurable modality segment length `Lmod` (c36). The experimental controls are opt-in.
- **Build and compare.** Rebuild with `make check` or `./build.sh`. Vector math is enabled by default. Use `DVMATH=0` to run the scalar path and `bench_equiv.py` to compare the two on the same snapshot. The current build targets x86-64 Linux with GCC 9+ and glibc/libmvec.
- **Integration results.** Both build commands passed. In a synthetic network with 114 neurons, the scalar and vector runs produced the same 650 spikes and the same `wX` sum. The original cjm2-v26 snapshot is required to reproduce the reported speedup. [Full upgrade and benchmark notes](docs/C37.md)

## Historical benchmark against the other backends

Historical combined-field benchmark (see [original notes](README.original.md)):

| Backend | Wall-clock time per simulated second | Speed relative to Python |
| --- | ---: | ---: |
| Python reference (`net_red3`) | ~200 s | 1× |
| Earlier fixed-step C (`cnet`) | ~100 s | ~2× |
| Event-driven C (`dnet`) | ~5.7 s | ~35.1× |

**dnet is approximately 35.1× faster than Python and 17.5× faster than the earlier C backend**, corresponding to wall-clock reductions of approximately 97.15% and 94.3%, respectively. The original notes also report 0.144 ms per kernel step; this is a separate kernel-level measurement, not the end-to-end field timing. The speedup ratios are calculated from the approximate combined-field timings.

The main optimizations are postsynaptic aggregation of linear conductance kernels (GA/GNr/GNd/GG), lazy closed-form updates of per-connection slow variables (x, wI, wX, wF, wC), and vectorized cellular loops. Python draws noise in the original sequence. The engine retains fixed-step cellular integration while using event-driven synaptic computation.

For a projected 60 simulated seconds at these rates, Python would take about 3 h 20 min, earlier C 1 h 40 min, and dnet 5 min 42 s. These are linear extrapolations, not additional benchmarks. This reduction can make repeated neural-field experiments much more practical.

**Validation boundary:** these are historical measurements, not independently reproduced 0.1 benchmarks; hardware, field size and detailed benchmark protocol are not specified in the original notes. The current backend supports only `plastic=False`; the speedup does not establish performance or equivalence for full plasticity or autonomous circuit learning. See [validation and limitations](docs/VALIDATION.md).

## Quick start

On x86-64 Linux with GCC 9+, glibc with libmvec, Make, and Python 3, run the following commands from the repository root:

```sh
python -m pip install -r requirements.txt
make
make check
```

`make check` builds the C libraries and checks that Python can load them. A full-field run requires three calibration files from the original experiments in the repository root: `adex_fit.json`, `gb_fit_net.json`, and `ipsp_cal.json`. Use the original calibration data for reproducible runs.

```python
import os
import numpy as np
import vis

os.environ['DNET'] = '1'
n, S = vis.build(seed=1)
vis.run(n, S, 100.0, np.random.default_rng(2))
```

Run this example from the repository root so the calibration files resolve. Inspect `n.spikes` for pairs of spike time and neuron index. Time is measured in milliseconds. The default integration step is 0.05 ms. The full-field example requires those calibration files and was not verified as part of this release.

## What is in this repository

| Component | Files | Role |
| --- | --- | --- |
| Event-driven backend | `dnet.c`, `dnet.py` | Active C kernel and Python binding |
| Reference and earlier backends | `net_red3.py`, `cnet.c`, `cnet.py` | Python reference and earlier fixed-step C port |
| Single-neuron model | `adex.py` | Shared AdEx + SK-like cellular dynamics |
| Field builder and helpers | `vis.py`, `append.py` | Network construction, backend selection, and network extension |
| Calibration files included | `epsp_cal.json`, `ca_fit2.json` | Excitatory postsynaptic potential and calcium calibration |
| Build and version files | `Makefile`, `requirements.txt`, `VERSION` | Shared-library build, Python dependencies, and version number |
| Historical source | `dnet_v1.c`–`dnet_v6.c` | Archived kernel revisions |

The project defines **one basic (trivial) neuron type and two derived (non-trivial) types**. The basic neuron has excitatory output and no autonomous pacemaking. A pacemaker supplies source activity through intrinsic drive. An inhibitory neuron uses GABAergic transmission. See [Architecture and interfaces](docs/ARCHITECTURE.md#neuron-types) for how those types are represented in code.

## Documentation

- [Architecture and interfaces](docs/ARCHITECTURE.md)
- [Validation and limitations](docs/VALIDATION.md)
- [Changelog](CHANGELOG.md)
- [Original development notes, English translation](README.original.en.md)

## License

The source is publicly visible. The repository currently provides no license grant. The author retains the decision on licensing.
