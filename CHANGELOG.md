# Changelog

English · [简体中文](CHANGELOG.zh-CN.md)

## 0.2 (c37) — 2026-12-16

- Enabled vectorized neuron math by default. Set `DVMATH=0` to compare with the scalar implementation.
- Integrated intent-share and mismatch gates, baseline subtraction, and configurable modality segment length.
- Added libmvec build support and a snapshot equivalence tool. The upgrade report measured 73.2 s to 50.6 s for 20 simulated seconds on cjm2-v26. [c37 technical notes](docs/C37.md)

## 0.1 — 2026-12-11

- Organized the initial repository. The 0.1 release of `dnet.c` corresponds to development version v6, which uses relative gating for the intent-driven adjustment described in the original notes.
- Retained v1–v6, the earlier C kernel, the Python reference model, and the two available calibration files.
- Added documentation for building, interfaces, validation, and limitations.
- v4 introduced the absolute formulation of 毛塞. v5 introduced the intent-driven adjustment (意图修孔). v6 made that adjustment relative. See the [original development notes](README.original.en.md) for details.
