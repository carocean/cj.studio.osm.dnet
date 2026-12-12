# cj.studio.osm.dnet

[English](README.md) · 简体中文

**版本 0.1** · 自显论工程：事件驱动神经场计算基底（dnet）。

本仓将 `net_red3` 网络档迁移到 C 事件驱动计算内核，保留 Python 接口、参考模型和历代内核。目标是降低神经场实验计算成本，而非宣称已实现自显回路或感知经验。

## 快速开始 / Quick start

Linux、GCC、Make、Python 3、NumPy、SciPy；在仓库根目录执行：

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

从仓库根目录运行此示例，以便读取标定文件。`n.spikes` 记录脉冲时间和神经元编号。时间单位为毫秒，默认步长 0.05 ms。上述完整场示例须补齐标定文件后运行，未在此次发布中验证。

## 项目组成

| 组成 | 文件 | 用途 |
| --- | --- | --- |
| 事件驱动后端 | `dnet.c`、`dnet.py` | 现行 C 内核及 Python 绑定 |
| 参考和早期后端 | `net_red3.py`、`cnet.c`、`cnet.py` | Python 参考模型和早期逐步 C 移植 |
| 单神经元模型 | `adex.py` | 共用的 AdEx + SK 样细胞动力学 |
| 造场及辅助工具 | `vis.py`、`append.py` | 建网、后端选择和网络接长 |
| 随仓标定 | `epsp_cal.json`、`ca_fit2.json` | 兴奋性突触后电位及钙动力学标定 |
| 构建和版本文件 | `Makefile`、`requirements.txt`、`VERSION` | 动态库构建、Python 依赖和版本号 |
| 历史源码 | `dnet_v1.c` 至 `dnet_v6.c` | 历代内核留档 |

项目定义**一种平凡神经元和两类派生的非平凡神经元**。平凡神经元以兴奋性输出为基型，本身无自主起搏。起搏元依靠内源驱动提供源动，抑制元采用 GABA 能传递。代码实现见[架构与接口](docs/ARCHITECTURE.zh-CN.md#神经元类型)。

## 文档

- [架构与接口](docs/ARCHITECTURE.zh-CN.md)
- [验证与限制](docs/VALIDATION.zh-CN.md)
- [版本历史](CHANGELOG.zh-CN.md)
- [原始研发说明](README.original.md)

## 许可证

公开源码不等于授予开源许可；许可证由作者确认，本次未擅自指定。
