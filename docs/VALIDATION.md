# Validation and limitations

English · [简体中文](VALIDATION.zh-CN.md)

The original development notes report approximately 0.144 ms per kernel step and 5.7 s of wall-clock time per simulated second for the combined field, compared with about 100 s for the earlier C kernel and 200 s for Python. These are historical measurements. This release did not independently reproduce them. The notes also report step-by-step equivalence checks for v1–v3. Their scope does not establish strict equivalence across all v6 configurations. Fast floating-point optimizations can also prevent bitwise agreement.

The current kernel supports `n.plastic=False` only. It omits full spine Ca/GB plasticity. The engine rejects configurations using `lmod`, `rfb`, `xagate`, `reres`, `iapass`, `ssa`, `het`, nonzero `ip`, and `wIF`. The `irule` setting supports only `bound` and `flow`, while `pgate` supports only the `gmaxp` path. The default Python model requires three calibration files omitted from the source package. This release retains the original files and scientific equations.

With the original calibration files, fix the network, input, random seed, and time step. Compare membrane potentials, spikes, slow variables, and gating trajectories step by step. Cover continuation across chunks, network extension, and the supported gate combinations. Measure performance and memory separately. The build and import checks cover software integration. Full-field behavior requires a separate experiment.
