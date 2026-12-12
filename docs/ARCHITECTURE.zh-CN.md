# 架构与接口

[English](ARCHITECTURE.md) · 简体中文

## 计算分层

`vis.py` 构造网络和环境输入；`net_red3.py` 提供 Python 参考状态与步进；`dnet.py` 通过 ctypes 绑定 NumPy 数组、建立出连接 CSR 和延时队列，并调用 `dnet.c`。C 端将线性 AMPA/NMDA/GABA 电导按后元聚合（GA/GNr/GNd/GG），逐连接慢变量 x、wI、wX、wF、wC 惰性补算。神经元采用 AdEx + SK；保留 GABA_B、TM 抑减及力迹门、欲门、毛塞等机制。事件驱动不意味着取消固定步长：细胞状态仍按固定步长 0.05 ms 推进。

## 神经元类型

三类神经元共用 AdEx + SK 样细胞方程。项目将基础型称为「平凡」，将两类派生型称为「非平凡」。

| 类型 | 判据 | 默认场中的实现 |
| --- | --- | --- |
| 平凡神经元 | 受输入驱动发放，输出兴奋性信号，本身无自主起搏 | 感受层 `E` 和兴奋场 `B`，输出谷氨酸 |
| 起搏元（非平凡） | 由内源驱动提供源动 | `A`，输出谷氨酸。`src` 开启时，内源电流由 `GP` 或 `GPA` 控制 |
| 抑制元（非平凡） | 通过 GABA 能传递产生抑制 | `D`，输出 GABA，包含快抑制，指定连接另有 GABA_B |

默认 `vis.build` 由这三种类型构成四个神经元群。`E` 和 `B` 采用同一种平凡神经元，区别在输入和接线。可选场配置可为其他神经元群复用这套细胞方程。

## 接口

- `vis.run(n,S,T,noise,inp=None,sigma=1.5,mu=0.3)` 分派到所选后端。各后端推进后的状态均可从 `n` 读取。
- `vis.build(seed, ...) -> (n,S)`：构造网络与场描述。`plast` 控制部分流经机制，与底层 `n.plastic` 并非同一开关。
- `dnet.run(n,S,T,noise,inp=None,sigma=1.5,mu=0.3,chunk=200)`：在原状态上继续推进 T 毫秒，返回 n；noise 为 NumPy Generator，inp 可为数组或时间函数。
- `DNET=1` 选择事件驱动；`CNET=1` 选择旧 C 内核；两者均未设置时走 Python 参考，两者同时启用时 `DNET` 优先。代码检查的是变量是否非空，因此禁用时应 unset，而不是设为 0。
- `DNOISE=1` 选择 C 内生噪声；默认 Python 抽样，便于参考对照。C 噪声不承诺与 NumPy 随机序列相同。
- `adex.run(p,I,T=300.,dt=0.05,Iext=None)` 用一个或多个输入电流运行单神经元模型，返回脉冲时间数组。拟合参数按 `adex.NAMES` 提供。
- `append.py` 提供网络接长辅助；`adex.py` 为单元模型；历史 C 内核 `dnet_v1.c` 至 `dnet_v6.c` 仅供追溯，默认构建 `dnet.c`。

C 与 Python 的结构体布局由源码 typedef 解析产生；需保持源文件与动态库一致。请从源码重新编译，不使用跨机器复制的二进制。
