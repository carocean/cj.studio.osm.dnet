# cj.studio.osm.dnet

[中文](README.md) · English

**Version 0.1** · An event-driven neural-field simulation engine for the Self-Manifestation project.

This repository ports the `net_red3` network model to an event-driven C kernel and retains the Python interface, reference model, and historical kernels. Its scope is to reduce the computational cost of neural-field experiments. Self-manifesting circuits and perceptual experience lie outside the results established by this release.

## Quick start

On Linux with GCC and Python 3, run the following commands from the repository root:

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

Time is measured in milliseconds. The default integration step is 0.05 ms. The full-field example requires those calibration files and was not verified as part of this release.

## Documentation

- [Architecture and interfaces](docs/ARCHITECTURE.en.md)
- [Validation and limitations](docs/VALIDATION.en.md)
- [Changelog](CHANGELOG.en.md)
- [Original development notes, English translation](README.original.en.md)

## License

The source is publicly visible. The repository currently provides no license grant. The author will determine the license.
