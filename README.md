# vLLM Agent Serving: Production LLM Inference Optimization, Prefix-Aware Gateway & Cloud Delivery

[![Engine](https://img.shields.io/badge/Engine-vLLM%20V1%20%7C%20SGLang-blue.svg)](https://github.com/vllm-project/vllm)
[![Model](https://img.shields.io/badge/Model-Qwen2.5--7B--AWQ-green.svg)](https://modelscope.cn/)
[![Gateway](https://img.shields.io/badge/Gateway-FastAPI%20%2B%20HRW-orange.svg)](https://fastapi.tiangolo.com/)
[![Cloud](https://img.shields.io/badge/Cloud-Aliyun%20PAI--EAS-0ea5e9.svg)](https://help.aliyun.com/zh/pai/)
[![Observability](https://img.shields.io/badge/Monitor-Prometheus-e6522c.svg)](https://prometheus.io/)
[![Hardware](https://img.shields.io/badge/GPU-Single%20NVIDIA%20A10%2024GB-76b900.svg)](https://www.nvidia.com/)

面向多轮 Agent 与高并发生产场景的**端到端大模型推理性能工程与云原生交付项目**。基于 **Qwen2.5-7B-Instruct (AWQ/GPTQ/BF16)**，在单卡 **NVIDIA A10 (24GB)** 与 **阿里云 PAI-EAS** 环境下，完整贯通「量化三维权衡 → 引擎架构基准 (vLLM V1 vs. SGLang) → KV Cache 抢占排障 → 企业级 Prefix-Aware 智能网关 → 开环泊松 Goodput 容量测绘 → Docker/PAI-EAS 生产部署」六大工程阶段。

---

## 系统整体架构

![System Architecture](system_architecture.jpg)

---

## 核心实测成果总览

| 阶段 | 核心实验内容 | 关键量化收益（实测数据） |
| :--- | :--- | :--- |
| **Phase 1–2** | HF 原生基线 vs. vLLM V1 量化三维评测（BF16 / GPTQ-Int8 / GPTQ-Int4 / AWQ-Int4） | 兼顾显存、KV Cache 扩容、高并发吞吐、延迟与 GSM8K 精度（95% Wilson CI），锁定 `Qwen2.5-7B-Instruct-AWQ` 帕累托最优解 |
| **Phase 3** | **vLLM V1 vs. SGLang** 架构深度基准（冷启动 / 多分支 Agent / Strict JSON） | 热态树状 Agent (C=16) 下 SGLang Mean/P99 TTFT 领先 **21.1% / 39.5%**（`185.5` / `192.4 ms`）、吞吐高 **11.1%**；`xgrammar` 严格 JSON **100% 合法**且近零吞吐损耗 |
| **Phase 4** | Prometheus `/metrics` 实时监控 + **KV Cache Preemption** 故障复现与调优 | 准入限流（`max-num-seqs=20`）+ 512-token Chunked Prefill，**Preemption `7 → 0`**，交互探针 P99 ITL 降 **92.2%**，全局 Max ITL 从 `8.53s` 压至 `0.15s`（**-98.3%**） |
| **Phase 5** | 企业级 **FastAPI Prefix-Aware 智能网关**（HRW 一致性哈希 + 过载兜底） | 双副本集群（66.2K 工作集）稳态缓存命中率 **`52.14% → 97.38%`**，P99 TTFT 降 **91.5%**（`3321 → 281 ms`），集群吞吐翻倍（**+100.1%**） |
| **Phase 6A** | **开环泊松到达**（Open-Loop Poisson）与严格 SLA **Goodput** 容量测绘 | 严格 SLA（`TTFT ≤ 500ms` & `TPOT ≤ 35ms`）下 Peak Goodput 从 `1.78` 推高至 **`5.21 req/s`（2.93×）**，精准定位 6.0 QPS 的 Decode 带宽墙 |
| **Phase 6B/6C** | Docker Compose / Prometheus 编排 + **阿里云 PAI-EAS** 真实云端部署验收 | 解决云端容器盘空间不足（`100GB Disk`）与单区缺货（多规格容错），公网流式验收 Turn 1 `185.7 ms` → Turn 2 **`27.8 ms`（-85.0%）**，单路解码 `~135 tok/s` |

---

## 分阶段实验分析与学术可视化

### Phase 1 & 2：量化三维权衡（显存 / 吞吐延迟 / GSM8K 精度）

在同一张 NVIDIA A10 (24GB) 上，以 HuggingFace Transformers 静态批处理（Batch=8）为基线，系统对比了 vLLM V1 下的 `BF16 (W16A16)`、`GPTQ-Int8 (W8A16)`、`GPTQ-Int4 (W4A16)` 与 `AWQ-Int4 (W4A16)` 四个版本，从**权重显存与可用 KV Cache 容量**、**多并发吞吐扩展（C=1/8/16）**、**TTFT/TPOT 延迟**以及 **GSM8K 数学推理准确率（含 95% Wilson 置信区间）**四个维度确定生产量化基线。

![Phase 2 Quantization Trade-off](reports/phase2_quantization_academic.png)

---

### Phase 3：vLLM V1 vs. SGLang 架构级深度对比

在相同硬件（A10）与量化模型（`Qwen2.5-7B-Instruct-AWQ`）下，围绕多分支树状 Agent 负载（~2.9K 上下文、4 RAG 分支）与 Strict JSON Schema 约束解码展开双引擎对比：

| 核心指标 (A10, AWQ-Int4) | vLLM V1 (Block-Hash APC) | SGLang (RadixAttention) | 对比结论 |
| :--- | :---: | :---: | :--- |
| **Warm Agent Mean TTFT (C=16)** | `235.1 ms` | **`185.5 ms`** | SGLang 快 **21.1%** |
| **Warm Agent P99 TTFT (C=16)** | `317.8 ms` | **`192.4 ms`** | SGLang 低 **39.5%** |
| **Warm Agent Output TPS (C=16)** | `1012 tok/s` | **`1124 tok/s`** | SGLang 高 **11.1%** |
| **Prefix Cache Hit Rate** | `97.9%` | **`98.9%`** | Token 级基数树优于 16-token 块哈希对齐 |
| **Warm Agent ITL (P50 / P95 / P99)** | `13.9 / 14.6 / 15.3 ms` | **`13.1 / 13.5 / 14.2 ms`** | 均贴近物理显存带宽极限，极低尾抖动 |
| **Strict JSON Guided TPS (C=16)** | **`1216 tok/s`** (`98.9%` 留存) | `1169 tok/s` (`111.5%` 留存) | 两者 `xgrammar` 均实现 **100% 合法**且近零损耗 |
| **Cold Prefill Mean TTFT (C=8)** | **`3363.5 ms`** | `9906.1 ms` | 短 Warmup 触发长序列 JIT + `page_size=1` 页表开销 |

![Phase 3 vLLM vs SGLang](reports/phase3_vllm_vs_sglang_academic.png)

---

### Phase 4：可观测性监控与 KV Cache Preemption 排障调优

在受限显存配额（`--gpu-memory-utilization 0.42`）下注入混合压力负载（8 条实时交互探针 + 40 条长输出后台请求 + 4 条 4.5K 超长“大象”文档突刺），通过自研异步 0.5s 粒度 Prometheus 采集器（`benchmark/metrics_scraper.py`）完整复现并根治线上抢占雪崩与队头阻塞（HoL Blocking）：

* **故障态（`max-num-seqs=128, max-num-batched-tokens=8192`）**：51 条请求同时涌入 `RUNNING`，`t=27.5s` 时 KV Cache 撞顶 **100%**，连续触发 **7 次 Preemption（抢占重算）**，导致交互探针 P99 ITL 飙升至 `1481.2 ms`，全局最大冻结达 **`8526.5 ms`**。
* **调优态（`max-num-seqs=20, max-num-batched-tokens=512`）**：准入控制将超额请求挡在 `WAITING` 队列形成平稳背压，KV Cache 峰值压至 **< 50%**、**Preemption 清零（0 次）**；细粒度 Chunked Prefill 将大象文档切片穿插计算，使探针 P99 ITL 暴降 **92.2%**（`115.6 ms`）、全局 Max ITL 压降 **98.3%**（`147.7 ms`）、常态 P95 ITL 优化 **42.2%**（`26.8 → 15.5 ms`）。

![Phase 4 Preemption Diagnostics](reports/phase4_preemption_academic.png)

---

### Phase 5：企业级 FastAPI 智能网关与 Prefix-Aware 路由

在单卡 A10 上切分部署 2 个独立 vLLM V1 推理副本（`8001` / `8002`，单副本 KV 容量 `44,032 tokens`，集群总容量 `88,064 tokens`），前方挂载自研异步网关（`gateway/app.py`）：

* **生产级治理能力**：通过 `401` API Key 鉴权拦截、`429` 令牌桶限流（实测突发序列 `[200, 200, 200, 429, 429]`）、0.5s 异步后端 `/metrics` 健康巡检、熔断重试、过载背压分流与零缓冲 SSE 流式透传。
* **工作集切分验证（28 租户、Working Set = 66,248 tokens，满足 $C_{\text{worker}} < W < 2C_{\text{worker}}$）**：

| 路由策略（Turns 2–4 稳态） | 稳态前缀命中率 | Mean TTFT | P95 TTFT | P99 TTFT | 集群输出吞吐 | 集群 QPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round-Robin（无状态轮询）** | `52.14%` | `1408.25 ms` | `2894.49 ms` | `3320.87 ms` | `155.19 tok/s` | `1.94` |
| **Prefix-Aware（HRW 一致性哈希）** | **`97.38%`** | **`163.88 ms`** | **`279.48 ms`** | **`280.82 ms`** | **`310.56 tok/s`** | **`3.88`** |
| **核心提升** | **+45.24 pp** | **-88.4% (8.6×)** | **-90.3%** | **-91.5% (11.8×)** | **+100.1% (2.0×)** | **2.0×** |

![Phase 5 Prefix-Aware Gateway](reports/phase5_gateway_academic.png)

---

### Phase 6：开环泊松 Goodput 容量规划与阿里云 PAI-EAS 生产交付

#### 6A. 开环泊松到达与严格 SLA Goodput 测绘
采用真实开环指数分布到达($\Delta t \sim \text{Exp}(\lambda)$，扫频 $\lambda \in \{1.5, 2.5, 3.5, 4.5, 6.0\}$ QPS），设定交互式 SLA 门槛为 **`TTFT ≤ 500 ms` 且 `TPOT ≤ 35 ms`**：

| Offered $\lambda$ (QPS) | RR P99 TTFT | PA P99 TTFT | RR SLA 达标率 | PA SLA 达标率 | RR Goodput | PA Goodput |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.5** | `1585.9 ms` | **`117.3 ms`** | `61.1%` | **`100.0%`** | `1.02 req/s` | **`1.75 req/s`** |
| **2.5** | `1869.1 ms` | **`123.9 ms`** | `49.0%` | **`100.0%`** | `1.22 req/s` | **`2.48 req/s`** |
| **3.5** | `1886.8 ms` | **`129.1 ms`** | `56.7%` | **`100.0%`** | `1.78 req/s` | **`3.25 req/s`** |
| **4.5** | `1505.2 ms` | **`151.8 ms`** | `11.2%` | **`100.0%`** | `0.50 req/s` | **`4.76 req/s`** |
| **6.0** | `4702.1 ms` | **`190.0 ms`** | `0.7%` | **`73.8%`** | `0.04 req/s` | **`5.21 req/s`** |

* **有效容量跃升 2.93×**：Peak SLA Goodput 从 Round-Robin 的 `1.78 req/s` 提升至 Prefix-Aware 的 **`5.21 req/s`**。
* **瓶颈物理转移**：在 `6.0 QPS` 时，Prefix-Aware 的 P99 TTFT 依然低至 `190.0 ms`（远优于 500ms 红线），违约源自 P99 TPOT 触及 `41.2 ms`（Decode 显存带宽墙），证明系统已彻底消除 Prefill 冗余计算并触达硬件理论容量极限。

![Phase 6 Open-Loop Poisson Goodput](reports/phase6_goodput_academic.png)

#### 6B & 6C. 容器编排与阿里云 PAI-EAS 云端实测验收
完成 IaaS 层（`gateway/Dockerfile`、`docker-compose.yml`、`deploy/prometheus.yml`）与 PaaS 层（`deploy/pai_eas_service.json`）双栈交付，并在阿里云华东1（杭州）PAI-EAS 成功拉起 `vllm:v0.25.0` + `Qwen/Qwen2.5-7B-Instruct-AWQ` 公网服务（配置 100GB 系统盘解决镜像解压磁盘耗尽，配置 3 档 GPU 规格兜底解决单区 `NoStock`）。远程流式验证（`benchmark/verify_eas.py`）结果如下：

```text
[PAI-EAS Turn 1] HTTP 200 | TTFT=185.7ms | TPOT=7.4ms | Chunks=24   # Cold Prefill
[PAI-EAS Turn 2] HTTP 200 | TTFT=27.8ms  | TPOT=7.5ms | Chunks=22   # Prefix Cache Hit (-85.0% TTFT)
[PAI-EAS Turn 3] HTTP 200 | TTFT=39.2ms  | TPOT=7.3ms | Chunks=24   # Steady ~135 tok/s Decode
```

---

## 项目目录结构

```text
vllm-agent-serving/
├── system_architecture.jpg           # 系统整体架构学术图
├── gateway/
│   ├── app.py                        # 企业级 FastAPI 智能网关（鉴权/限流/熔断/HRW 前缀路由）
│   └── Dockerfile                    # 网关生产镜像构建文件
├── benchmark/
│   ├── metrics_scraper.py            # 0.5s 粒度异步 Prometheus /metrics 采集器
│   ├── eval_phase4_preemption.py     # Phase 4 KV Cache 抢占压测与逐字 ITL 分析
│   ├── eval_phase5_gateway.py        # Phase 5 网关治理自检与双副本路由 A/B 评测
│   ├── eval_phase6_poisson.py        # Phase 6 开环泊松到达与 SLA Goodput 容量测绘
│   ├── verify_eas.py                 # 阿里云 PAI-EAS 公网流式与前缀缓存验收脚本
│   └── plot_phase*_academic.py       # 顶会浅色学术风四联图绘制脚本（300 DPI PNG + 矢量 PDF）
├── scripts/
│   ├── run_phase4.sh                 # Phase 4 故障态 vs. 调优态全自动对比脚本
│   ├── run_phase5.sh                 # Phase 5 双副本 + 网关一键拉起与压测脚本
│   └── run_phase6_poisson.sh         # Phase 6 泊松扫频全自动评测脚本
├── deploy/
│   ├── prometheus.yml                # Prometheus 抓取配置（网关 + 多副本 vLLM）
│   └── pai_eas_service.json          # 阿里云 PAI-EAS 真实生产部署配置（多规格容错 + 100GB 盘）
├── reports/                          # 全阶段原始 JSON/CSV 数据、学术 PNG/PDF 图表与验收日志
├── docker-compose.yml                # 生产级双副本 vLLM + FastAPI 网关 + Prometheus 编排
└── README.md
```

---

## 快速复现与生产部署

### 1. 一键本地 Docker Compose 生产编排（双副本 + 网关 + Prometheus）

```bash
docker compose up -d --build
curl [http://127.0.0.1:8080/healthz](http://127.0.0.1:8080/healthz)
curl [http://127.0.0.1:8080/admin/backends](http://127.0.0.1:8080/admin/backends)
```

### 2. 运行全自动基准评测（单机多副本模拟）

```bash
bash scripts/run_phase4.sh          # KV Cache 抢占复现与 Chunked Prefill 调优
bash scripts/run_phase5.sh          # FastAPI 网关治理验收与 Round-Robin vs. Prefix-Aware 评测
bash scripts/run_phase6_poisson.sh  # 开环泊松到达 SLA Goodput 容量测绘
```

### 3. 阿里云 PAI-EAS 远程服务验收

参考 `deploy/pai_eas_service.json` 在 PAI-EAS 部署服务后，执行：

```bash
python benchmark/verify_eas.py \
  --endpoint "<YOUR_PAI_EAS_ENDPOINT>" \
  --token "<YOUR_PAI_EAS_TOKEN>" \
  --model "qwen2.5-7b-awq"
```

---

## 引用与致谢（References & Acknowledgements）

本项目的实验基准、量化选型、引擎对比、智能网关路由及云端部署基于以下开源项目、学术研究与平台设施构建，特此致谢：

### 开源模型与评测集
* **Qwen2.5**：[Qwen/Qwen2.5-7B-Instruct](https://github.com/QwenLM/Qwen2.5) 及其官方 AWQ / GPTQ 量化权重（Qwen Team, Alibaba Cloud），权重拉取加速依托 [ModelScope 魔搭社区](https://modelscope.cn/)。
* **GSM8K**：Cobbe et al., *Training Verifiers to Solve Math Word Problems* (OpenAI, 2021)，用于 Phase 2 量化后推理精度退化与 95% Wilson 置信区间评估。

### 推理引擎、算子与结构化解码
* **vLLM**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023) — [vllm-project/vllm](https://github.com/vllm-project/vllm)（PagedAttention、V1 Engine、Automatic Prefix Caching 与 Chunked Prefill）。
* **SGLang**：Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (NeurIPS 2024) — [sgl-project/sglang](https://github.com/sgl-project/sglang)（RadixAttention 基数树前缀缓存架构）。
* **AWQ & GPTQ / Marlin**：Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* (MLSys 2024)；Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (ICLR 2023)。
* **XGrammar**：Dong et al., *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models* (MLSys 2025) — [mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar)，用于 Phase 3 严格 JSON Schema 约束解码评测。
* **FlashInfer**：Ye et al., *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving* — [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)，为引擎底层采样与注意力计算提供加速。

### 路由算法、工程框架与云基础设施
* **Rendezvous (HRW) Hashing**：Thaler & Ravishankar, *Using Name-Based Mappings to Increase Hit Rates* (IEEE/ACM ToN, 1998)，为 Phase 5 Prefix-Aware 智能网关提供一致性前缀亲和分片算法。
* **服务与可观测性生态**：[FastAPI](https://github.com/fastapi/fastapi)、[Uvicorn](https://www.uvicorn.org/)、[HTTPX](https://www.python-httpx.org/)、[Prometheus](https://prometheus.io/)、[HuggingFace Transformers](https://github.com/huggingface/transformers) 与 [Docker Compose](https://docs.docker.com/compose/)。
* **云端算力与部署平台**：阿里云人工智能平台 **PAI-DSW**（本地开发与基准压测环境）与 **PAI-EAS**（云原生弹性推理服务生产部署与验收）。
