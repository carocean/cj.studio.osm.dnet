# cj.studio.osm.dnet

[English](README.md) · 简体中文

**版本 0.2（c37）** · 自显论工程：事件驱动神经场计算基底（dnet）。

本仓将 `net_red3` 网络档迁移到 C 事件驱动计算内核，保留 Python 接口、参考模型和历代内核。目标是降低神经场实验计算成本，而非宣称已实现自显回路或感知经验。

研究背景：[自显论官网 · 自显论研究门户](https://carocean.github.io/zh/) · [English research website](https://carocean.github.io/)。

## 0.2（c37）升级了什么

- **神经元运算提速。** c37 通过 glibc 的 libmvec 向量化 `Bn`、`EX`、`CA` 的 exp/log。升级包在含 2,304 个神经元、65,502 条连接的 cjm2-v26 快照上报告，模拟 20 秒的墙钟时间从 **73.2 秒降到 50.6 秒（约 1.45 倍）**，脉冲哈希和 `wX` 总和一致。
- **增加场控制机制。** c29–c30 加入意向份额门和前元归一，c33–c34 加入失配反门和失配推瞩，c35 加入流经减基，c36 允许用 `Lmod` 设置模态段长。实验机制须显式开启。
- **构建和对照。** 用 `make check` 或 `./build.sh` 重编。向量数学默认启用，设 `DVMATH=0` 切回标量，再用 `bench_equiv.py` 对照同一快照。当前构建面向 x86-64 Linux，需 GCC 9+ 和带 libmvec 的 glibc。
- **集成验证。** 两条构建入口均已通过。在 114 个神经元的合成网络上，标量与向量路径的 650 个脉冲逐条一致，`wX` 总和一致。复测上述提速需要原始 cjm2-v26 快照。[完整升级说明与基准复验](docs/C37.zh-CN.md)

## 与其他后端的历史性能对照

依据[原始研发说明](README.original.md)中的联合场历史实测：

| 计算后端 | 每仿真 1 秒所需墙钟时间 | 相对 Python 速度 |
| --- | ---: | ---: |
| Python 参考基底（`net_red3`） | 约 200 秒 | 1 倍 |
| 旧逐步 C 基底（`cnet`） | 约 100 秒 | 约 2 倍 |
| 事件驱动 C 基底（`dnet`） | 约 5.7 秒 | 约 35.1 倍 |

**dnet 相对 Python 基底加速约 35.1 倍，相对旧 C 基底加速约 17.5 倍**；墙钟耗时分别减少约 97.15% 和 94.3%。原始记录还给出内核每步 0.144 ms，这是单独的内核级指标，不等同于联合场端到端耗时。加速倍数由上述近似墙钟时间计算。

主要加速机制：将线性突触电导核按后元聚合（GA/GNr/GNd/GG）；逐连接慢量（x、wI、wX、wF、wC）采用惰性闭式补算；细胞循环向量化；Python 噪声仍按原序抽取。细胞积分仍采用固定步长，突触计算采用事件驱动。

以仿真 60 秒为例，按上述速率线性估算，Python 需约 3 小时 20 分钟，旧 C 需约 1 小时 40 分钟，dnet 仅需约 5 分 42 秒。这是推算而非新增实测。其工程意义在于显著降低神经场反复实验的时间成本，使快速迭代更可行。

**验证边界：**以上为原始历史实测，0.1 发布未独立复测；原始说明未列出硬件、场规模及完整基准协议。现行内核仅支持 `plastic=False`，不能将上述加速或等价性直接推广至完整可塑性及自主成律实验。详见[验证与限制](docs/VALIDATION.zh-CN.md)。

## 快速开始 / Quick start

x86-64 Linux、GCC 9+、带 libmvec 的 glibc、Make、Python 3、NumPy、SciPy；在仓库根目录执行：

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
