# FirstLLM 100M · Colab 满血一代对照组

本目录是 [`FirstLLM`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM) 的独立云端实验副本（**原 `FirstLLM/` 保持一字不动作为初代 31M 本地基准**）。

## 1. 实验定位与严格控制变量

- **严格保持原版不变的模块**：
  - `model/llama.py`：与初代 `FirstLLM` 字节级 100% 一致（标准手写 Attention + RoPE + GQA + SwiGLU + RMSNorm，无 FlashAttention / QK-Norm / KV Cache）。
  - `data/dataset.py`：与初代 `FirstLLM` 字节级 100% 一致（保留按行 `open/close` 与现场实时分词，刻意在 A100 上暴露真实 IO/算子瓶颈，留作 [`二代模型升级蓝图.md`](file:///c:/Users/DELL/Desktop/LLM/二代模型升级蓝图.md) 的优化对照基线）。
  - `tokenizer/tokenizer.json`：直接复用 16,000 词表，保证开局理论 Loss 均为 $\ln(16000) \approx 9.68$，可直接与 31M 一代横向比 Loss / PPL。
- **仅做的三项必要调整**：
  1. **参数松绑（`config/llm_config.py`）**：扩至精确 **100.39M 参数**（`dim=768, n_layers=14, n_heads=12, n_kv_heads=4`），针对 Colab A100 设 `batch_size=64, accum=4`（L4 传 `--batch-size 32 --accum-steps 8`）。
  2. **高纯度 20 亿 Tokens 混合语料（`data/download_corpus.py`）**：严格按 **Chinchilla 1:20 缩放定律**（$100.4\text{M} \times 20 \approx 2.0\text{B}$ Tokens）流式拉取 **80% `Fineweb-Edu-Chinese-V2.1 (4_5 最高分目录)` + 20% 中文维基**，同时物理隔离切出 2,000 条固定验证集 `val.jsonl`。
  3. **真断点续训（`train_pretrain.py`）**：原子写入 `ckpt/pretrain_last.pt`（含 `model + optimizer + step + 已读样本位点`），配合确定性采样器实现 Colab 断网重连后零浪费无缝续跑。

## 2. 上 Colab 操作速览

1. 先把本仓库的最新本地提交推送到你的 GitHub（`git push`），或把 `FirstLLM_100M_Colab/` 上传至云盘。
2. 在 Google Colab 打开 [`colab_train.ipynb`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/colab_train.ipynb)，运行时切换为 **A100 (40GB)** 或 **L4 (24GB)**。
3. 依次运行 Cell 1 $\to$ Cell 8：先跑 2 分钟 Cell 4 测速记录真实 `tok/s`，再跑 Cell 5 正式吃饱 20 亿 Tokens，接着 Cell 6 跑几分钟 SFT，Cell 7 抽测聊天，Cell 8 自动释放 GPU。
