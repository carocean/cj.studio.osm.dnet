# cj.studio.osm.dnet

中文 · [English](README.en.md)

**Version 0.1** · 自显论工程：事件驱动神经场计算基底（dnet）。

本仓将 `net_red3` 网络档迁移到 C 事件驱动计算内核，保留 Python 接口、参考模型和历代内核。目标是降低神经场实验计算成本，而非宣称已实现自显回路或感知经验。

## 快速开始 / Quick start

Linux、GCC、Python 3、NumPy、SciPy；在仓库根目录执行：

```sh
python -m pip install -r requirements.txt
make
make check
```

`make check` 验证编译和 Python 动态库加载，不验证完整神经场。完整场运行前必须从原实验取得 `adex_fit.json`、`gb_fit_net.json`、`ipsp_cal.json`，置于仓库根目录。原始交付未包含这三份文件；不得以虚构参数代替。

```python
import os
import numpy as np
import vis
os.environ['DNET'] = '1'
n, S = vis.build(seed=1)
vis.run(n, S, 100.0, np.random.default_rng(2))
```

时间单位为毫秒，默认步长 0.05 ms。上述完整场示例须补齐标定文件后运行，未在此次发布中验证。

## 文档

- [架构与接口](docs/ARCHITECTURE.md)
- [验证与限制](docs/VALIDATION.md)
- [版本历史](CHANGELOG.md)
- [原始研发说明](README.original.md)

## License

公开源码不等于授予开源许可；许可证由作者确认，本次未擅自指定。
