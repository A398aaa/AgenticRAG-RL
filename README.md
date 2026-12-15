# Agentic RAG with Reinforcement Learning

面向中文金融报告多跳问答的 Agentic RAG 实验项目，覆盖数据构建、混合检索、多智能体问答、SFT/GRPO 训练与分跳评测。

> 本仓库发布项目实现与复现实验所需配置。原始报告语料、派生数据集、向量索引、模型权重以及上游训练框架副本不随仓库分发。训练流程需要按下文安装相应依赖，并自行准备模型和数据。

## 项目亮点

- **多跳数据构建**：围绕中国零售上市公司半年度报告生成种子 QA 和 2–4 跳组合问答，配套可答性验证与检索可达性过滤。
- **Agent 闭环**：使用 LangGraph 编排 Planner、Executor、Verifier、Synthesizer，支持检索、验证、补充搜索和答案生成。
- **混合检索**：结合 BGE-M3 向量检索、BM25、知识图谱检索，并支持 RRF 融合与 Cross-Encoder 重排。
- **训练和评测**：包含 Qwen3-4B LoRA SFT、verl 多轮 Agentic GRPO 的数据准备/配置，以及按跳数统计的自动评测与消融脚本。

## 实验摘要

以下数字来自项目实验记录与简历描述，结果依赖对应模型、语料、提示词和评测设置；本仓库不包含可直接复现这些数字的模型权重和完整数据。

| 项目 | 记录结果 |
|---|---|
| 数据筛选 | 797 条训练样本、185 条测试样本 |
| 长链样本扩充 | 4-hop 样本从 13 条增加至 107 条 |
| 知识图谱消融 | 3–4 跳复杂比较题 F1 提升 0.075–0.098 |
| 两阶段 GRPO | LLM Judge Correctness / Faithfulness 为 0.334 / 0.199；SFT 基线为 0.279 / 0.169 |

## 目录结构

```text
core/
├── agents/       # Planner、Executor、Verifier、Synthesizer 与 LangGraph
├── retrieval/    # 向量、BM25、图检索、融合和重排
├── scripts/      # 数据准备、索引构建、训练数据转换和评测入口
├── evaluation/   # 指标、LLM Judge、分跳评测和消融
├── training/     # SFT/GRPO 配置、奖励函数和启动脚本
├── api/          # 可选 API 服务
├── llm/          # OpenAI 兼容模型客户端
├── config.py
└── requirements.txt
```

## 环境准备

推荐 Linux + NVIDIA GPU。纯推理和部分数据脚本也可在 CPU 环境使用；SFT/GRPO 训练通常需要多 GPU，并依赖匹配版本的 PyTorch、CUDA、LLaMA-Factory 和 verl。

```bash
cd core
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

安装与你的硬件和 CUDA 版本匹配的 PyTorch。需要训练时，另行安装兼容版本的 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 和 [verl](https://github.com/volcengine/verl)；训练依赖与版本示例见 `requirements-verl.txt` 和 `training/` 下的脚本。

## 配置模型与数据

LLM 通过 OpenAI 兼容接口调用。根据 `llm/client.py` 中的模型配置，配置相应服务地址、模型名称和密钥。不要将真实密钥提交到 Git。

```bash
# 示例：本地 vLLM 服务
export VLLM_BASE_URL="http://localhost:9097/v1"
export AGENT_LLM_MODEL="Qwen3-4B"
export PROMPT_LANG="zh"

# 语料和索引目录按本地实际位置设置
export NEWS_CORPUS_DIR="/path/to/financial_corpus"
export NEWS_INDEX_DIR="/path/to/indexes"
```

向量模型和重排模型（如 BGE-M3、BGE Reranker）需要自行下载并配置 `MODEL_HUB`。数据构建脚本位于 `scripts/`；具体命令参数以各脚本的 `--help` 和 `README` 为准。

## 常用流程

```bash
cd core

# 构建检索索引（需要先准备语料和模型）
python scripts/build_index.py --help

# 生成/转换训练数据
python scripts/gen_seed_qa.py --help
python scripts/prepare_agentic_grpo_data.py --help

# 评测
python scripts/eval_agentic.py --help
python scripts/run_cloud_eval.py --help
```

SFT/GRPO 启动脚本和配置位于 `training/`。训练前请检查脚本中的模型路径、数据路径、GPU 数量、服务地址和输出目录，并按本机环境调整。训练依赖体量较大，不建议在未核对配置时直接启动。

## 评测维度

项目包含答案指标、LLM Judge 正确性/忠实度指标、检索与分跳分析，以及知识图谱等组件的消融评测。入口和实现见 `evaluation/`、`scripts/eval_agentic.py` 与 `scripts/run_cloud_eval.py`。

## 安全与数据说明

- 仅使用你有权处理和分享的语料、模型及生成数据。
- API 密钥通过环境变量或本地未跟踪配置提供；不要提交密钥、`.env` 文件或私人数据。
- 向量索引、缓存、训练输出和模型权重默认由 `.gitignore` 排除。

## License

项目代码尚未指定统一许可证。仓库内各依赖的许可证各自适用；在确认项目代码授权前，请勿将其视为已授予任意再分发或商用许可。
