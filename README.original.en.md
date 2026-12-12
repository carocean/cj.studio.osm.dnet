# Event-driven engine dnet

[中文原稿](README.original.md) · English translation

Development archive, 2026-12-11 21:10.

An event-driven implementation of the same `net_red3` model: AdEx + SK, per-connection AMPA/NMDA/GABA kernels, GABA_B, Tsodyks–Markram depression, flow-dependent strengthening (wX), the fast layer (wF), shallow traces (wC), and the mechanisms called 力迹门, 欲门, and 毛塞 in the original.

- `dnet.c` is the C kernel. It aggregates GA, GNr, GNd, and GG conductances per postsynaptic neuron using the same linear kernels, lazily updates slow per-connection variables (x, wI, wX, wF, wC) in closed form, and vectorizes the cellular loop.
- `dnet.py` is the Python interface. Setting `DNET=1` routes `vis.run(n,S,T,noise,inp)` to this engine with the same signature. Python samples noise in blocks in the original order, reproducing the stepwise sequence. Structure fields are generated from typedefs in `dnet.c`.
- Original build command: `gcc -O3 -march=native -ffp-contract=off -ffast-math -fopenmp-simd -shared -fPIC -o libdnet.so dnet.c -lm`.
- Reported performance: 0.144 ms per kernel step and approximately 5.7 s of wall time per simulated second for the combined field, versus about 100 s for the earlier C kernel and 200 s for Python.
- Supports only `plastic=False`. It excludes plasticity-only quantities such as spine Ca.

## Versions

- v1–v3: Initial implementation and stepwise checks against `net_red3`.
- v4: Absolute formulation of 毛塞. With `pmode=1`, the trace of the maintained channel multiplies the e→b gain by up to `1+pA`. The original describes this as “intent waiting.”
- v5: Intent-driven adjustment (意图修孔). The `cgate` mechanism scales the shallow-trace writing rate by `cg0+(1−cg0)·min(1,gtr/pK)^exponent`.
- v6 (current `dnet.c`): Relative formulation of the adjustment. `cgrel` uses `gtr` divided by the maximum across all dimensions.
- Channel-specific traces (experimental change p2) alter the channel-indexed `igk`, `igc`, and `rgc` tables and thresholds. They leave the C kernel intact.

## Other files

- `cnet.c` and `cnet.py`: Earlier stepwise C port, reported at 2.9× the Python speed and superseded by dnet.
- `net_red3.py`: Python reference model.
- `adex.py`, `vis.py`, and `append.py`: Dependencies.
- `epsp_cal.json` and `ca_fit2.json`: Calibration files.
