# 架构与接口

中文 · [English](ARCHITECTURE.en.md)

## 计算分层

`vis.py` 构造网络和环境输入；`net_red3.py` 提供 Python 参考状态与步进；`dnet.py` 通过 ctypes 绑定 NumPy 数组、建立出连接 CSR 和延时队列，并调用 `dnet.c`。C 端将线性 AMPA/NMDA/GABA 电导按后元聚合（GA/GNr/GNd/GG），逐连接慢变量 x、wI、wX、wF、wC 惰性补算。神经元采用 AdEx + SK；保留 GABA_B、TM 抑减及力迹门、欲门、毛塞等机制。事件驱动不意味着取消固定步长：细胞状态仍按步推进。

## 接口

- `vis.build(seed, ...) -> (n,S)`：构造网络与场描述。`plast` 控制部分流经机制，与底层 `n.plastic` 并非同一开关。
- `dnet.run(n,S,T,noise,inp=None,sigma=1.5,mu=0.3,chunk=200)`：在原状态上继续推进 T 毫秒，返回 n；noise 为 NumPy Generator，inp 可为数组或时间函数。
- `DNET=1` 选择事件驱动；`CNET=1` 选择旧 C 内核；两者均未设置时走 Python 参考。代码检查的是变量是否非空，因此禁用时应 unset，而不是设为 0。
- `DNOISE=1` 选择 C 内生噪声；默认 Python 抽样，便于参考对照。C 噪声不承诺与 NumPy 随机序列相同。
- `append.py` 提供网络接长辅助；`adex.py` 为单元模型；历史 C 内核 `dnet_v1.c` 至 `dnet_v6.c` 仅供追溯，默认构建 `dnet.c`。

C 与 Python 的结构体布局由源码 typedef 解析产生；需保持源文件与动态库一致。请从源码重新编译，不使用跨机器复制的二进制。
