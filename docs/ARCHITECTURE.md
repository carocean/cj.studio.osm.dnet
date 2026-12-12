# Architecture and interfaces

English · [简体中文](ARCHITECTURE.zh-CN.md)

## Simulation layers

`vis.py` builds the network and provides environmental input. `net_red3.py` defines the Python reference state and stepping logic. `dnet.py` binds NumPy arrays through ctypes, builds the outgoing connectivity in compressed sparse row (CSR) format and the delay queue, and calls `dnet.c`.

The C kernel aggregates linear AMPA, NMDA, and GABA conductances by postsynaptic neuron (GA, GNr, GNd, and GG). It updates the per-connection slow variables x, wI, wX, wF, and wC lazily. Neurons use an AdEx + SK model. The kernel retains GABA_B, Tsodyks–Markram depression, and mechanisms named 力迹门, 欲门, and 毛塞 in the development notes. The event-driven kernel still advances cellular state on a fixed 0.05 ms time step.

## Neuron types

All three types share the AdEx + SK-like cell equations. The project uses *trivial* for the base neuron type and *non-trivial* for the two derived types.

| Type | Defining property | Implementation in the default field |
| --- | --- | --- |
| Basic neuron (trivial) | Input-driven firing with excitatory output and no autonomous pacemaking | Sensory `E` and excitatory field `B`; glutamatergic output |
| Pacemaker (non-trivial) | Provides source activity through intrinsic drive | `A`; glutamatergic output with intrinsic current controlled by `GP` or `GPA` when `src` is enabled |
| Inhibitory neuron (non-trivial) | Produces inhibition through GABAergic transmission | `D`; GABA output with fast inhibition and GABA_B on selected connections |

The default `vis.build` configuration instantiates four populations from these three types. `E` and `B` use the same basic neuron and differ in inputs and connectivity. A population added by an optional field configuration can reuse the same cellular dynamics.

## Interfaces

- `vis.run(n, S, T, noise, inp=None, sigma=1.5, mu=0.3)` dispatches to the selected backend. Read the updated state from `n` for all backends.
- `vis.build(seed, ...) -> (n, S)` constructs the network and field description. The `plast` argument controls parts of the flow mechanism independently of the underlying `n.plastic` flag.
- `dnet.run(n, S, T, noise, inp=None, sigma=1.5, mu=0.3, chunk=200)` advances the existing state by T milliseconds and returns n. Pass a NumPy Generator as `noise` and an array or time-dependent function as `inp`.
- `DNET=1` selects the event-driven C kernel. `CNET=1` selects the earlier C kernel. With both variables unset, the Python reference is used. If both are set, `DNET` takes precedence. The code treats any nonempty value as enabled, including `0`.
- `DNOISE=1` enables noise generation in C. The default samples noise in Python to support reference comparisons. The C generator has no guarantee of reproducing NumPy's random sequence.
- `adex.run(p, I, T=300., dt=0.05, Iext=None)` runs the single-neuron model over one or more input currents and returns spike-time arrays. Supply the fitted parameters listed in `adex.NAMES`.
- `append.py` provides network extension helpers. `adex.py` defines the single-neuron model. The historical kernels `dnet_v1.c` through `dnet_v6.c` are retained for reference. The default build uses `dnet.c`.

The Python bindings derive C structure layouts from the source typedefs. Build the shared library from the matching source on the target machine.
