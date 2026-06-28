# PSLM: Personality Slow-Learning Modulator

> **性格即累积交互记忆** — AI 性格从使用中涌现，而非被预设。

PSLM 是一个轻量级框架（<2KB），通过 Hebbian 共激活在数百轮交互中学习紧凑的性格向量，仅通过系统提示注入来调节 LLM 行为。无需权重访问、无需激活访问、无需 logit 访问——适用于任何黑盒 LLM。

## 安装

```bash
pip install -e .
# 或直接使用
cd pslm && python run_experiments.py
```

## 快速开始

```python
from pslm import PSLM

# 初始化：5维性格向量
pslm = PSLM(k=5, eta_0=0.01, tau=200, gamma=0.001, epsilon=0.1)

# 每轮对话后更新
pslm.update(user_message="今天心情真好！", ai_response="很高兴听到这个！")

# 获取当前性格注入的 prompt
prompt = pslm.get_personality_prompt()
print(prompt)
```

## 核心算法

```
第 t 轮:
1. 用户消息 → LLM_extract → u (k维, [0,1])
2. AI 回复  → LLM_extract → a (k维, [0,1])
3. ΔP = η₀·exp(-t/τ)·u·a - γ·(P-0.5) - ε·W·(P-0.5)
4. P ← clip(P + ΔP, 0, 1)
5. 软混合: fragment_i = P_i·T_i_pos + (1-P_i)·T_i_neg
6. 注入系统提示
```

## 性格维度

| 维度 | 高值端 (P→1) | 低值端 (P→0) |
|------|-------------|-------------|
| 1 | 主动 (Proactive) | 被动 (Reactive) |
| 2 | 严谨 (Rigorous) | 随意 (Casual) |
| 3 | 温暖 (Warm) | 分析型 (Analytical) |
| 4 | 幽默 (Humorous) | 严肃 (Serious) |
| 5 | 简洁 (Concise) | 详尽 (Verbose) |

## 实验

```bash
python run_experiments.py
```

运行 7 个实验 (E0-E6)，覆盖收敛性、关键期、性格惯性、可重复性、基线对比和消融研究。

## 引用

论文即将发布。暂引用 ARIS 项目：

```bibtex
@software{pslm2026,
  title     = {PSLM: Personality Slow-Learning Modulator},
  author    = {L-IV-VI-L},
  year      = {2026},
  url       = {https://github.com/L-IV-VI-L/pslm}
}
```

## 许可证

MIT License
