# 事件驱动基底 dnet（留档，2026-12-11 21:10）

[English translation](README.original.en.md) · 中文原稿

与 net_red3（网络档：AdEx+SK、逐连接 AMPA/NMDA/GABA 核、GABA_B、TM 抑减、流经加深 wX、快层 wF、浅痕 wC、力迹门/欲门/毛塞）同一模型之事件驱动写法。

- dnet.c：C 核。每后元聚合电导 GA/GNr/GNd/GG（线性核，数学全同）；逐连接慢量（x、wI、wX、wF、wC）惰性闭式补算；向量化细胞循环。
- dnet.py：Python 接口。`vis.run` 于环境变量 DNET=1 时转此；签名同 `vis.run(n,S,T,noise,inp)`。噪声由 Python 按原序整块抽取（与逐步同一序列）。结构体字段由 dnet.c 之 typedef 自动生成。
- 编译：`gcc -O3 -march=native -ffp-contract=off -ffast-math -fopenmp-simd -shared -fPIC -o libdnet.so dnet.c -lm`
- 速度：核每步 0.144 ms；联合场约 5.7 s 墙钟/仿真秒（旧 C 约 100 s，Python 约 200 s）。
- 只支持 plastic=False（不含仅作用于可塑之 spine Ca 等量）。

## 版本
- v1–v3：首版与核对（与 net_red3 逐步等价核对过）。
- v4：毛塞绝对式（pmode=1：维到之道之迹乘性放大 e→b，至多 1+pA；"意向在等"）。
- v5：意图修孔（cgate：浅痕刻速乘 cg0+(1−cg0)·min(1,gtr/pK)^幂）。
- v6（现行 dnet.c）：修孔相对式（cgrel：gtr/全维最大）。
- 力迹按道（活体改动 p2）不改 C 核，只改下标表（igk/igc/rgc 按道）与阈。

## 其余
- cnet.c/cnet.py：早先之逐步 C 移植（2.9× 快），已为 dnet 所代。
- net_red3.py：参考模型（Python）。adex.py、vis.py、append.py：依赖。epsp_cal.json、ca_fit2.json：标定。
