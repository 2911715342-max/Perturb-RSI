# Perturb-RSI: Dual-Loop, Leakage-Guarded Minimal Recursive Self-Improvement for Single-Cell Perturbation Prediction

> **《深度学习》课程期末大作业可复现代码仓库**  
> 方向：AI + 生物信息学（单细胞 CRISPR 扰动响应预测）  
> 特点：**零外部付费 API 依赖、纯本地确定性可复现（同时预留沙箱化 OpenAI/DeepSeek/Ollama LLM 接口）、含五组受控实验与解析梯度单元测试**

---

## 1. 系统核心设计（为什么是真 RSI 而非普通 HPO？）

**Perturb-RSI** 将递归自我改进清晰解耦为三层闭环 $(\theta_t, H_t, \mathcal{M}_t)$：

1. **内环模型参数与自训练飞轮（$\theta_t$）**（`src/perturb_rsi/model.py`）：
   - 纯 NumPy 全解析反向传播神经网络（通过 $10^{-5}$ 有限差分梯度校验），支持图残差多跳传播、靶基因直接敲低先验、低秩双线性/Hadamard 组合上位交互头以及 **Systema 残差对齐损失**；
   - 内置**替换式自训练**（复现 Shumailov et al. *Nature* 2024 模型坍缩）与**验证过滤锚定累积自训练**（复现 Gerstgrasser et al. COLM 2024 / $\text{ReST}^{\text{EM}}$ 防坍缩机制）。
2. **外环可执行生信框架（$H_t$）**（`src/perturb_rsi/harness.py`, `auditor.py`, `verifier.py`）：
   - 自动演进供体残差中心化、Mixscape 启发的 1D 两分量 EM 逃逸细胞过滤、仅训练折先验 GRN 虚假边裁剪、多跳图传播、谱特征融合、上位网络架构、损失函数与集成规模；
   - 通过 **MAP-Elites $4\times 4$ 质量—多样性（QD）档案库** 保留垫脚石生态位，由 **静态/运行时防泄漏与反坍缩审计器（`LeakageAndCollapseAuditor`）** 执行硬门控拦截与回滚；
   - 仅利用可观测 `Val-Eval` 单细胞均值评分（不泄漏因果真值与逃逸标签），**完全封存**未见供体 $D_3$ 与 $28$ 个严格未见单/双基因扰动组成的 `Test-OOD`。
3. **元层二阶递归改进策略（$\mathcal{M}_t$）**（`src/perturb_rsi/meta_policy.py`）：
   - 从完全无信息的零先验（$\Omega_0 = \mathbf{0}, \boldsymbol{\omega}_0 = \mathbf{0}$）启程，依据 6 维可观测生物失效诊断与净增益动态学习诊断—算子亲和力矩阵 $\Omega_t$；
   - 自动从优胜谱系中合成复合**宏算子（Macro-Operators）**、自适应调节探索温度并执行**元退化回滚（Meta-Rollback）**；
   - 可序列化迁移至全新独立调控网络域（Domain B），实现可证伪的二阶收敛加速。

---

## 2. 仓库目录结构

```text
Perturb-RSI/
├── README.md                              # 本说明文档
├── requirements.txt                       # 最小依赖（numpy, pandas, matplotlib, PyYAML）
├── pyproject.toml                         # 包配置文件
├── src/perturb_rsi/
│   ├── benchmark.py                       # 多供体机理 Perturb-seq 基准 + 真实 .npz 数据加载器
│   ├── baselines.py                       # 固定基线：Control-Mean / Systematic-Shift / Ridge-Linear
│   ├── model.py                           # 解析反向传播图残差与双线性上位神经网络 + AdamW
│   ├── harness.py                         # 可执行 BioHarness 规范、EM 逃逸过滤、先验图去噪与 14 类算子
│   ├── auditor.py                         # 静态/运行时防泄漏与反坍缩硬门控审计器
│   ├── verifier.py                        # 抗古德哈特多维验证器 + 6 维生物失效诊断 + 无护栏反例验证器
│   ├── meta_policy.py                     # MAP-Elites 档案库 + 二阶递归元策略 + 宏算子合成 + 元回滚
│   ├── engine.py                          # 双层 RSI 编排引擎（支持 5 种受控消融与迁移模式）
│   └── llm_adapter.py                     # OpenAI/DeepSeek/Ollama 兼容沙箱化 LLM 框架补丁接口
├── experiments/
│   ├── run_all.py                         # 一键复现全部 5 组多随机种子受控实验
│   ├── audit_results.py                   # 打印全部实验指标、95% Bootstrap CI 与演化配置审计
│   └── plot_figures.py                    # 生成全部 6 张 300-DPI 实验结果与架构图（输出至 results/figures/）
├── tests/
│   └── test_perturb_rsi.py                # 单元测试：20 组合梯度校验、防泄漏拦截、确定性、.npz与LLM沙箱
└── results/                               # 完整原始 JSON/CSV 实验日志、导出冠军 Harness 代码与实验图
```

---

## 3. 快速安装与一键复现

需要 Python $\ge 3.10$（无需 GPU，无需付费 API）：

```bash
pip install -r requirements.txt

# 1. 运行全部单元测试（含解析梯度有限差分校验、防泄漏审计与确定性检查）
python tests/test_perturb_rsi.py

# 2. 运行全部 5 组多随机种子受控实验（5 seeds，约 5–6 分钟）
python -u experiments/run_all.py

# 3. 核验完整实验统计日志与 95% 扰动簇级 Bootstrap 置信区间
python experiments/audit_results.py

# 4. 生成全部 6 张 300-DPI 实验图至 results/figures/
python experiments/plot_figures.py
```

---

## 4. 核心实证结果摘要（5 随机种子，完全封存 Test-OOD）

| 方法 / 变体 | All-Gene $r$（易虚高） | DE-Pearson | Combo DE-$r$ | Systema-$r$（特异性） | Epistasis-$r$ | DE 方向一致率 | DE-MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control-Mean | 0.9419 | 0.0000 | 0.0000 | -0.0910 | -0.0723 | 0.0000 | 0.4325 |
| Systematic-Shift | 0.9487 | 0.5940 | 0.4927 | 0.0000 | 0.0000 | 0.8274 | 0.3454 |
| Ridge-Linear | 0.9342 | 0.4433 | 0.3347 | 0.0656 | 0.0000 | 0.7489 | 0.3733 |
| Seed-$H_0$ | 0.9443 | 0.4888 | 0.4448 | 0.1581 | 0.3730 | 0.7809 | 0.3282 |
| Unguarded-RSI（代理分 0.9297） | 0.9574 | 0.6991 | 0.6694 | **0.4586** | 0.5394 | 0.8806 | 0.2616 |
| Greedy-SingleLoop | 0.9622 | 0.7897 | 0.7059 | 0.6136 | 0.4786 | 0.8811 | 0.2218 |
| Random-Search | 0.9628 | 0.8293 | 0.7246 | 0.7003 | 0.3429 | 0.8826 | 0.2073 |
| Archive-NoMeta | **0.9641** | 0.8279 | 0.7359 | 0.7022 | 0.3966 | 0.8829 | **0.1949** |
| **Perturb-RSI（完整双层+元递归）** | 0.9637 | **0.8351** | **0.7516** | **0.7042** | **0.4618** | **0.8886** | 0.1956 |

- **内环模型坍缩实验（Exp 3，7 代）**：替换式自消费使 Systema-$r$ 从 `0.7455 → 0.4522`、双基因上位效应从 `+0.3444 → -0.0872`、尾部展宽萎缩 `28.3%`；锚定过滤累积策略保持有界稳定（DE-$r$ `0.8490`，Systema-$r$ `0.7312`）。
- **二阶递归跨生物域迁移（Exp 4，Domain A → Domain B）**：迁移元策略 $\mathcal{M}_T$ 将达标 `DE-r >= 0.72` 步数从 `3.80` 步压缩至 **`1.80` 步（加速 `2.11×`）**，前 12 步早期样本效率由 `0.7676` 升至 **`0.8170`（`+0.0494`）**，继续适应模式将终态跨种子标准差降低 `67.7%`。

---

## 5. 可选接入外部大模型（LLM Harness Proposer）

默认全部实验均**零 API 依赖、纯本地确定性复现**。如需体验外部大模型驱动的框架补丁提议，可通过环境变量配置兼容 OpenAI / DeepSeek / Ollama 的接口，调用 `perturb_rsi.llm_adapter.LLMHarnessProposer`，所有生成补丁均须通过同一套白名单与 `LeakageAndCollapseAuditor` 防泄漏沙箱校验。
