# FirstLLM 100M 改动拆解与 Colab 实战全流程说明

> **为什么要写这份文档？**
> 代码虽然已经帮你配齐了，但只有**搞懂每一处“为什么这么改、不改会踩什么坑”**，这次 100M 从零训练才真正算你自己的经验。
> 本文分三部分：① 新老版本逐文件差异对账；② 每一处改动背后的工程原理；③ Google Colab 云端训练全流程与断网复活指南。

---

## 一、全局对照表：哪些一字未动？哪些动了？

为了保证实验的严谨性（**控制变量，专门用原版一代代码去暴露真实瓶颈，给二代优化提供公平 Baseline**），[`FirstLLM_100M_Colab/`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab) 和原版 [`FirstLLM/`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM) 的差异严格分为三档：

| 状态 | 文件 | 与原版 `FirstLLM` 的关系 | 为什么这么安排？ |
|---|---|---|---|
| 🟢 **一字未动** | [`model/llama.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/model/llama.py) | **100% 字节级一致** | 保留最纯粹的一代架构（手写 Attention、无 FlashAttention / QK-Norm / KV Cache） |
| 🟢 **一字未动** | [`data/dataset.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/data/dataset.py) | **100% 字节级一致** | 刻意保留每条样本 `open/close` + 现场 CPU 分词，上 A100 亲眼测出它对吞吐的真实拖累 |
| 🟢 **一字未动** | [`tokenizer/tokenizer.json`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/tokenizer/tokenizer.json) | **原样复用 16,000 词表** | 词表完全相同，开局理论 Loss 均为 $\ln(16000) \approx 9.68$，可直接与 31M 一代横向比 Loss / PPL |
| 🟡 **轻度松绑** | [`config/llm_config.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/config/llm_config.py) | 升到 100.39M + 调大 Batch | 给 A100/L4 大显存松绑，加验证集路径与固定随机种子 |
| 🟡 **轻度松绑** | [`data/download_sft.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/data/download_sft.py)、[`train_sft.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/train_sft.py) | 去硬编码镜像 + 命令行 Batch | Colab 直连原生 HF 提速；SFT 支持命令行切大 Batch 和保存优化器断点 |
| 🔵 **核心重写** | [`data/download_corpus.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/data/download_corpus.py) | 升级为 20 亿 Tokens 混合拉取 | 原版维基全量仅 ~4 亿 Tokens 远不够喂饱 100M；新版按 Chinchilla 1:20 精准凑足 20 亿 Tokens |
| 🔵 **核心重写** | [`train_pretrain.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/train_pretrain.py) | 升级为**真断点续训 + 固定验证** | 原版只存权重不存优化器和步数，在 Colab 长时跑一旦断网直接白烧算力 |
| 🔵 **全新文件** | [`colab_train.ipynb`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/colab_train.ipynb) | Colab 一键驾驶舱 | 串好挂载云盘、软链接防丢档、拉语料、测速、训练、验收与自动关机 |

---

## 二、逐文件精讲：每一处修改到底在干嘛？

### 1. [`config/llm_config.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/config/llm_config.py) —— 扩到 100M 与给大显卡“松绑”

#### ① 模型尺寸怎么精准凑成 100M？
* **原版 `FirstLLM` (`small`)**：`dim=512, n_layers=8, n_heads=8, n_kv_heads=4` $\implies$ **31.79M 参数**
* **新版 (`100m`)**：`dim=768, n_layers=14, n_heads=12, n_kv_heads=4` $\implies$ **100.39M 参数**
* **参数账本校验**：
  - 每个注意力头宽度 `head_dim = 768 // 12 = 64`（保持 GPU 最喜欢的 64 维）；
  - GQA 分组 `12 // 4 = 3:1`；
  - SwiGLU 隐藏层宽度按 $\frac{8}{3} \times 768 = \mathbf{2048}$（正好是 64 的整倍数，Tensor Core 吃满）；
  - 词表共享 Embedding 占 $16000 \times 768 = 12.29\text{M}$（占总参数 **12.2%**，完美落在 10%~20% 黄金区间，剩下 87.8% 参数全留给 14 层 Transformer 推理）；
  - Chinchilla 1:20 喂饱目标：$100.39\text{M} \times 20 = \mathbf{2.01\text{ 亿} \times 10 = 20.1\text{ 亿 Tokens}}$！

#### ② 为什么 Batch 从 `8 × 16` 改成 `64 × 4`？
* **原版（4GB 3050）**：一次只能吞 8 条样本，被迫攒 16 趟梯度才更新一次参数（等效 batch = 128）。这就像用小推车来回推 16 趟，显卡核心大部分时间吃不饱；
* **新版（40GB A100）**：直接换大卡车一次拉 `64` 条，攒 `4` 趟更新一次（等效 batch = `256`，每步约 10 万 Tokens，吃满 20 亿 Tokens 约 20,000 步）；若改用 24GB L4，命令行传 `--batch-size 32 --accum-steps 8` 即可保持同样的等效 batch = 256。

#### ③ 新增的 4 个训练控制字段
* `val_path = "data/processed/val.jsonl"`、`eval_interval = 500`、`eval_batches = 32`：每 500 步拿**同一批固定验证集**考试，判断模型是不是真在变聪明（而不是在背训练集）；
* `seed = 42`：固定全局随机种子——这是后面实现“断网后数据一字不重、一字不漏精准续读”的前提。

---

### 2. [`data/download_corpus.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/data/download_corpus.py) —— 20 亿 Tokens 高纯度混合语料流水线

原版只从国内镜像拉 5 万篇中文维基百科（约 300MB），有四个致命局限。新版重写主要解决了以下 **5 个核心问题**：

1. **拆掉写死的国内镜像（Colab 必改！）**
   * 原版第 26 行写死 `os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"`。Colab 位于海外 Google 机房，绕回国内镜像反而极慢或超时；
   * 新版默认直连原生 `huggingface.co`（几十~上百 MB/s），只有手动传 `--hf-mirror` 时才切国内镜像。
2. **精准锁定 `Fineweb-Edu-Chinese-V2.1` 的 `4_5` 最高分目录（关键避坑！）**
   * `opencsg/Fineweb-Edu-Chinese-V2.1` 按教育质量分了 `2_3`、`3_4`、`4_5` 三个子目录；
   * 如果不指定 `data_dir="4_5"`，Hugging Face 默认按字母序会先从 `2_3` 拉一堆低分网文！新版显式传入 **`data_dir="4_5"`**，直取 70GB / 460 亿 Tokens 里写作最清晰连贯的顶级中文科普教学语料。
3. **80% Edu + 20% 维基交错混合 + 自动兜底补齐**
   * 按 `4 条 Fineweb-Edu : 1 条中文维基` 交替写入，天然混匀语料来源；
   * 中文维基全量大概 4~5 亿 Tokens，脚本内置检测：一旦维基读尽，自动提示并把剩余配额无缝切由 `Fineweb-Edu (4_5)` 补齐到严格满足 **20 亿 Tokens**。
4. **用真实分词器批量计数（`encode_batch` 提速 10 倍）**
   * 原版按“文章篇数”估算，根本不知道喂了多少 Token；
   * 新版加载现有的 `tokenizer/tokenizer.json`，每攒 256 块调一次 Rust 多线程 `tokenizer.encode_batch()`，按真实 Token 数精确数满 `2,000,000,000` 才停，同时把每块字符长度调到 `chunk_chars = 650`（配合 16k 中文词表切出来约 450~500 Tokens，紧贴 `max_seq_len=512` 窗口）。
5. **开局先物理隔离切出 `val.jsonl`（2,000 条）**
   * 最开始先按 4:1 切出 2,000 条写入 `data/processed/val.jsonl`，再开始写 `pretrain.jsonl`，保证验证集与训练集 **0 重叠**。

---

### 3. [`train_pretrain.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/train_pretrain.py) —— 真断点续训与工程监控（最核心改造）

**原版 `train_pretrain.py` 上 Colab 跑十几小时必踩的 4 个大坑：**
1. **假断点**：每 200 步只存了 `model.state_dict()`——断网重启后，AdamW 的两本笔记本（`m` 方向动量和 `v` 地形陡度）全丢、余弦学习率从头重来、也不知道已经读到第几条数据（只能从头重吃旧数据，导致重复刷题过拟合）；
2. **写坏档风险**：直接覆盖目标文件，如果刚好写入到一半时 Colab 断连，新旧文件一起报废；
3. **加载显存泄漏**：原版用 `torch.load(..., map_location="cuda")`，加载 1.2GB 断点字典时在显存里同时留了两份拷贝；
4. **学习率小 Bug & 缺观测指标**：原版余弦公式 `0.1 + 0.5*(1+cos)` 顶部实际达到了 `1.1 * lr`；且日志没打 `tok/s` 吞吐和峰值显存，没法给二代优化留对比数据。

**新版用 5 个干净利落的机制全部修平：**

1. **`ResumableRandomSampler`（不动 `dataset.py` 实现精准续读的核心代码！）**
   ```python
   class ResumableRandomSampler(Sampler):
       def __iter__(self):
           g = torch.Generator()
           g.manual_seed(self.seed)                           # 固定种子每次洗出同一份顺序 perm
           perm = torch.randperm(self.data_len, generator=g).tolist()
           return iter(perm[self.start_index:])               # 续训时直接跳过前 start_index 条！
   ```
   每次存盘记录已消费样本总数 `samples_consumed`。断网重连后直接切片 `perm[samples_consumed:]`，做到 **已训数据 1 条不重读、未训数据 1 条不遗漏**，且哪怕中途换了 `batch_size` 也能精确接上！
2. **原子写入 `atomic_save()` + `Ctrl+C` 紧急保命**
   * 所有存档一律先写 `.tmp` 临时文件，写完再调用操作系统级原子操作 `os.replace(tmp, target)` 秒级替换；
   * 主循环套上 `try ... except KeyboardInterrupt:`，哪怕手动点停止也会自动触发一次紧急存盘再退出。
3. **三类权重文件各司其职**
   * `ckpt/pretrain_last.pt`（**约 1.2 GB**）：真断点，包含 `model + optimizer(m/v) + epoch + step + samples_consumed + tokens_seen + best_val_loss`。因为存了 FP32 权重 + 两本 FP32 动量账本，所以体积是纯权重的 **3 倍**！
   * `ckpt/pretrain_best.pth`（**约 400 MB**）：纯模型权重，每当验证集 `val_loss` 创历史新低自动更新（后续做 SFT 首选用它！）。
   * `ckpt/pretrain_final.pth`（**约 400 MB**）：纯模型权重，完整跑完最后一轮时保存。
4. **CPU 安全加载防显存泄漏**
   * `torch.load(last_ckpt_path, map_location="cpu")` $\to$ 还原权重和优化器 $\to$ 立刻 `del ckpt; gc.collect(); torch.cuda.empty_cache()`。本地 4GB 3050 冒烟实测已证实，续训前后峰值显存纹丝不动（1.90 GB）。
5. **全维度工业级观测（双轨日志：`train_pretrain.log` + `metrics.jsonl`）**
   * 修复余弦公式为 `min_lr + 0.5 * (lr - min_lr) * (1 + cos)`；
   * 同步输出人类易读的 `logs/train_pretrain.log` 与每行一条 JSON 的 `logs/metrics.jsonl`（方便后续直接写脚本画一代 vs 二代对比图），完整记下 **12 项黄金指标**：
     - 收敛质量：`loss`、`ppl`、`val_loss`、`val_ppl`、`lr`
     - 训练稳定性心电图：裁剪前梯度范数 `grad_norm_avg / max`、`clip_pct`（触发梯度裁剪的比例）
     - 硬件与瓶颈抓现行：`tok/s`、**`mfu%`（显卡理论算力利用率）**、**`data%`（GPU 干等 CPU 加载/分词的占比）**、**`pad%`（Padding 补 0 白浪费的矩阵格数占比）**、`vram_live / vram_peak`、`step_ms`
     - 进度与账单核对：`seen`（累计有效 Token）、`elapsed`（含断网续训累计的总墙上耗时）与绝对时间戳 `ts`；
   * 加上 `--max-steps 40 --no-resume --no-save` 即可 2 分钟无损测速摸底。

---

### 4. [`data/download_sft.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/data/download_sft.py) & [`train_sft.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/train_sft.py)
* `download_sft.py`：仅取消硬编码国内镜像，改为可选 `--hf-mirror`；
* `train_sft.py`：保留原版 SFT 对话模板和 `loss_mask`（只对回答算 Loss），仅把原来写死的 `batch_size=16, accum=4` 抽出为命令行参数（默认 `32 × 2 = 64`），同时给 SFT 断点加上了 `optimizer` 保存和 CPU 安全加载。

---

## 三、Google Colab 完整云端训练流程图解

### 1. 先看懂 Colab 的“双硬盘”物理结构（防丢档 + 防慢死的核心）

```text
┌──────────────────── Colab 虚拟机（断网即清空！）────────────────────┐
│                                                                     │
│  /content/Thymi-LLM/FirstLLM_100M_Colab/                            │
│    ├── data/processed/pretrain.jsonl  ← 放本地高速 SSD（读得飞快！） │
│    ├── ckpt/  ─────────(软链接 ln -s)─────────┐                      │
│    └── logs/  ─────────(软链接 ln -s)─────────┼──┐                   │
└───────────────────────────────────────────────┼──┼───────────────────┘
                                                ▼  ▼
┌─────────────────── Google 云端硬盘（永久不丢！）────────────────────┐
│  /content/drive/MyDrive/FirstLLM_100M_ckpt/                         │
│    ├── pretrain_last.pt   (1.15GB 真断点，每 500 步原子覆盖)         │
│    ├── pretrain_best.pth  (383MB 验证集最优底座)                     │
│    ├── pretrain_final.pth (383MB 最终底座)                           │
│    ├── sft_final.pth      (383MB 最终对话模型)                       │
│    └── logs/                                                        │
│        ├── train_pretrain.log (易读预训练全记录)                     │
│        ├── metrics.jsonl      (结构化 JSON 指标，一键画对比曲线)     │
│        ├── train_sft.log      (易读 SFT 微调日志)                    │
│        ├── sft_metrics.jsonl  (结构化 SFT 指标)                      │
│        └── eval_chat.txt      (Cell 7 抽测对话原样归档留给二代对比)  │
└─────────────────────────────────────────────────────────────────────┘
```

* **为什么数据放本地盘、权重软链接到云盘？**
  Google Drive 是网络挂载盘，如果把 8GB 语料放云盘里反复 `open/close` 读取，网络延迟会把训练拖慢 10 倍！而放本地高速盘读得飞快，但断网会清空——所以用一条 `ln -s` 软链接把 `ckpt/` 指去云盘，做到**“代码不用改一行路径，读高速本地盘、存永久云盘”**！

---

### 2. 手把手执行 8 个 Cell（完整起飞检查单）

#### 🛫 起飞前（本地电脑，10 秒）
在本地终端把最新提交推上你的 GitHub 仓库（这样 Colab 直接一条 `git clone` 就能拉齐全部代码）：
```bash
git push
```

#### 🖥️ 打开 Colab 笔记本
1. 打开 [Google Colab](https://colab.research.google.com/) $\to$ 选择上传（或从 GitHub 导入）[`FirstLLM_100M_Colab/colab_train.ipynb`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/colab_train.ipynb)；
2. 顶部菜单 **`代码执行程序` $\to$ `更改运行时类型`** $\to$ 选择 **`A100 GPU (40GB)`**（千万别选不支持原生 `bf16` 的老 `T4`！）。

#### ⚡ 依次运行 Cell 1 $\to$ Cell 8

| 阶段 | 执行什么 | 大致耗时 | 核心作用与你在看什么 |
|---|---|---|---|
| **Cell 1** | 挂 Google Drive + `git clone` + 建 `ckpt/` 软链接 | ~1 分钟 | 打通本地代码与永久云盘存档通道 |
| **Cell 2** | `pip install -q tokenizers datasets` + `nvidia-smi` | ~30 秒 | 不重装 PyTorch（Colab 自带 CUDA 版），核验显卡与 100.39M 参数量 |
| **Cell 3** | 跑 `download_corpus.py` + `download_sft.py` | ~15-30 分钟 | 原生直连 HF 流式拉满 **20 亿 Tokens（~8GB）** + 2,000 条验证集 + 5 万条 SFT 问答 |
| **Cell 4** | **2 分钟吞吐测速**（`--max-steps 40 --no-save`） | ~2 分钟 | **必跑！** 记下真实 `tok/s` 和 `vram`，算出跑满 20 亿 Tokens 的精确小时数与点数预算 |
| **Cell 5** | **正式 Pretrain 预训练**（跑满 20 亿 Tokens） | A100 ~8-14 小时 | 盯住开局 `val_loss ≈ 9.68`，看 `loss` 平稳滑落到 ~2.8~3.3，每 500 步自动落盘云端 |
| **Cell 6** | **SFT 监督微调**（2 个 Epoch） | A100 ~5-10 分钟 | 自动捡取 `pretrain_best.pth` 当底座，教会 100M 模型遵循问答模板 |
| **Cell 7** | **当场对话抽测** | ~10 秒 | 跑 4 个固定中文问题，直接肉眼验收 100M 吃饱版比初代 31M 聪明了多少 |
| **Cell 8** | **`runtime.unassign()` 自动释放 GPU** | 秒完 | **防烧点铁律！** 确认云盘文件齐了之后自动退租机器，防止发呆白扣计算单元 |

---

### 3. 万一中途断网 / Colab 超时断连了怎么办？（3 步无缝复活）

不要慌，你的 `pretrain_last.pt` 稳稳躺在 Google Drive 的 `FirstLLM_100M_ckpt/` 里，最多只损失最近不到 500 步的进度：
1. 重新分配一台 A100 机器，**依次重新运行 Cell 1、Cell 2、Cell 3**（挂载云盘连回旧断点 + 把本地盘语料重新拉下来）；
2. **跳过 Cell 4，直接运行 Cell 5**！
3. 只要看到控制台打出：
   ```text
   [续训] 检测到真断点，从 CPU 安全加载：ckpt/pretrain_last.pt
   [续训就绪] epoch=1, step=8500/20000, 跳过已读样本=2,176,000 ...
   ```
   就说明权重、AdamW 动量、学习率和数据位置已 100% 精准接续！

---

## 四、边跑边观察：留给二代模型的“抓瓶颈清单”

既然这版的核心使命之一就是**给下一代找优化靶子**，跑 Cell 4 和 Cell 5 时，建议顺手记下这 **4 个实战数字** 写进笔记：

1. **真实吞吐 `tok/s`**：记下 A100 跑原版手写 Attention + `dataset.py` 到底是多少 `k tok/s`（如果比理论值低很多，顺手另开一个终端看 `nvidia-smi` 里的 `GPU-Util` 是不是经常从 99% 掉到 20%——那就是 `dataset.py` 反复 `open/close` 和实时分词把 A100 饿着了！）；
2. **峰值显存 `vram`**：记下 `batch_size=64` 占了多少 GB（将来二代换成 `SDPA FlashAttention` 后对比激活显存砍掉多少）；
3. **验证集曲线（`step 0 → 500 → ... → 终点` 的 `val_loss` 与 `val_ppl`）**：这是将来二代加上 `QK-Norm + 残差缩放 + Packing` 后同台对比的黄金标尺；
4. **SFT 后的真实对话质感**：把 Cell 7 吐出来的 4 段回答截个图留档，等二代训完用一模一样的 4 个问题盲测对比！
