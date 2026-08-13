<div align="center">
    <h1>
    MiDashengLM-Gen
    </h1>
    <b><em>基于 LLM 驱动自回归流匹配的统一音频场景生成</em></b>
    <p>
    </p>
    <a href="https://arxiv.org/abs/2608.11804"><img src="https://img.shields.io/badge/arXiv-2608.11804-b31b1b" alt="arXiv"></a>
    <img src="https://img.shields.io/badge/HuggingFace-555555" alt="HuggingFace"><a href="https://huggingface.co/mispeech/midashenglm-gen"><img src="https://img.shields.io/badge/Model-FFD21E" alt="Model"></a>
    <img src="https://img.shields.io/badge/Demo-555555" alt="Demo"><a href="https://xingws.github.io/midashenglm-gen-demo/"><img src="https://img.shields.io/badge/Page-0366d6" alt="Demo Page"></a>
    <a href="https://github.com/xiaomi-research/midashenglm-gen"><img src="https://img.shields.io/badge/GitHub-Repo-181717" alt="GitHub"></a>
</div>

**[English](README.md)**

MiDashengLM-Gen 是一个端到端框架，将预训练大语言模型和音频分词器作为骨干，结合逐 token 条件流匹配，实现**自回归、可变长度的混合音频场景生成**。模型能够从结构化文本描述中生成 16 kHz 的连贯音频场景，同时融合语音、音乐、音效和环境声。

## 亮点

- **自回归生成 + 逐 token 流匹配** — 将 LLM 序列建模与连续流生成相结合，通过可学习的停止头实现可变长度输出
- **LLM 条件化的高维音频隐空间** — 基于 LLM 隐状态条件，在 768 维语义-声学潜在空间（25 Hz）上生成音频，无需量化即可实现丰富的声学建模
- **音频-文本对齐预训练** — 在生成训练之前将音频隐空间映射到 LLM 的 token 空间，弥合模态鸿沟，是跨模态生成的必要条件
- **强大的语音清晰度 + 竞争力的混合音频质量** — 在 Seed-TTS 上接近专用 TTS 系统的性能，同时保持混合音频场景生成能力，支持 **9 种语言**和情感控制

## 模型架构

![架构图](assets/architecture.png)

*左：训练流程（流匹配损失）。右：推理流程（自回归生成）。*

**核心组件：**

| 组件 | 详情 |
|------|------|
| **音频分词器** | DashengTokenizer → 768 维隐向量 @ 25 Hz，经音频投影器下采样至 5 Hz |
| **LLM 骨干网络** | Qwen3-1.7B，全参数微调 |
| **流匹配 DiT** | 16 层，隐维度 2048，8 注意力头，MLP 比率 4.0 |
| **推理** | 10 步 Euler ODE 求解器，CFG 引导强度 2.0 |
| **停止头** | 可学习的二分类器，用于可变长度截断 |
| **输出** | 16 kHz 单声道 WAV，自动截断 |

## 输入格式

输入采用结构化多视角描述格式，通过特殊 token 标记音频场景的不同方面。缺失元素使用 `<|unknown|>` 占位。

| Token | 描述 | 示例 |
|-------|------|------|
| `<\|caption\|>` | 整体场景描述 | A comedian delivering a punchline followed by uproarious crowd laughter and an upbeat jazz band hit |
| `<\|asr\|>` | 语音转录内容 | And that is why I never buy cheap luggage anymore! |
| `<\|speech\|>` | 说话人特征（声音、情感、语速等） | expressive comedic male voice |
| `<\|sfx\|>` | 音效 | uproarious crowd laughter |
| `<\|music\|>` | 音乐描述 | sudden upbeat jazz band sting |
| `<\|env\|>` | 环境/氛围声 | intimate comedy club |

## 快速开始（HuggingFace）

```bash
pip install torch torchaudio "transformers>=4.51" einops safetensors soundfile tqdm numpy x-transformers
```

```python
from transformers import AutoModel
import soundfile as sf

model = AutoModel.from_pretrained("mispeech/midashenglm-gen", trust_remote_code=True)
model = model.cuda()

result = model.generate(
    "<|caption|> A comedian delivering a punchline followed by uproarious crowd laughter and an upbeat jazz band hit "
    "<|asr|> And that is why I never buy cheap luggage anymore! "
    "<|speech|> expressive comedic male voice "
    "<|music|> sudden upbeat jazz band sting "
    "<|sfx|> uproarious crowd laughter "
    "<|env|> intimate comedy club"
)

sf.write("output.wav", result["audio"], result["sample_rate"])
```

**批量生成：**

```python
texts = [
    "<|caption|> A comedian delivering a punchline followed by uproarious crowd laughter and an upbeat jazz band hit <|asr|> And that is why I never buy cheap luggage anymore! <|speech|> expressive comedic male voice <|music|> sudden upbeat jazz band sting <|sfx|> uproarious crowd laughter <|env|> intimate comedy club",
    "<|caption|> Upbeat instrumental music with occasional whistling and low audio quality. <|asr|> <|unknown|> <|speech|> <|unknown|> <|sfx|> Intermittent whistling emerges in later segment alongside persistent instrumental playback. <|music|> Bright melodic composition with guitar, piano, and rhythmic percussion elements, maintaining a consistently upbeat character. <|env|> Low-fidelity recording with compressed dynamics and limited frequency response.",
]
result = model.generate(texts)
for i, audio in enumerate(result["audio"]):
    sf.write(f"output_{i}.wav", audio, result["sample_rate"])
```

**生成参数：**

```python
result = model.generate(
    "...",
    eval_cfg=2.0,           # 无分类器引导强度
    stop_threshold=0.5,     # 停止预测阈值
    min_stop_step=5,        # 最小生成步数
    seed=42,                # 随机种子
)
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `eval_cfg` | 2.0 | 无分类器引导强度 |
| `stop_threshold` | 0.5 | 用于音频截断的停止概率阈值 |
| `min_stop_step` | 5 | 停止前的最小生成步数 |
| `seed` | None | 随机种子（可复现） |


## 高级用法（源码）

如需基于 checkpoint 的推理或本地评估，请克隆本仓库并通过 `infer.py` 直接使用。

### 安装

```bash
uv sync
# 运行推理：
#   uv run python infer.py ...   （推荐，自动使用 .venv）
# 或
#   source .venv/bin/activate && python infer.py ...
```

### 单条文本生成

```bash
# 首次运行时自动从 Zenodo 下载 checkpoint
uv run python infer.py \
    --text "<|caption|> A comedian delivering a punchline followed by uproarious crowd laughter and an upbeat jazz band hit <|asr|> And that is why I never buy cheap luggage anymore! <|speech|> expressive comedic male voice <|music|> sudden upbeat jazz band sting <|sfx|> uproarious crowd laughter <|env|> intimate comedy club" \
    --output_dir ./output

# 或显式指定 checkpoint 路径
uv run python infer.py \
    --resume /path/to/DashengLM-Gen-checkpoint.pth \
    --text "<|caption|> A comedian delivering a punchline followed by uproarious crowd laughter and an upbeat jazz band hit <|asr|> And that is why I never buy cheap luggage anymore! <|speech|> expressive comedic male voice <|music|> sudden upbeat jazz band sting <|sfx|> uproarious crowd laughter <|env|> intimate comedy club" \
    --output_dir ./output
```

### 批量生成（JSONL）

每行为一个 JSON 对象，包含 `audio_id` 和 `caption`（或 `content`）字段：

```jsonl
{"audio_id": "sample_001", "caption": "<|caption|> A comedian delivering a punchline followed by uproarious crowd laughter and an upbeat jazz band hit <|asr|> And that is why I never buy cheap luggage anymore! <|speech|> expressive comedic male voice <|music|> sudden upbeat jazz band sting <|sfx|> uproarious crowd laughter <|env|> intimate comedy club"}
```

```bash
uv run python infer.py \
    --resume /path/to/DashengLM-Gen-checkpoint.pth \
    --input_list /path/to/your_input.jsonl \
    --output_dir ./output
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--resume` | *(可选)* | Checkpoint 路径。省略时自动从 Zenodo 下载 |
| `--text` | — | 单条文本输入 |
| `--input_list` | — | 批量输入 JSONL 文件 |
| `--output_dir` | `./output` | 输出目录 |
| `--eval_cfg` | 2.0 | 无分类器引导强度 |
| `--batch_size` | 16 | 批量推理大小 |
| `--seq_len` | 从 ckpt 读取 | 最大音频 token 长度 |
| `--seed` | 0 | 随机种子 |
| `--quiet` | — | 隐藏进度条 |
| `--stop_threshold` | 0.5 | 停止概率阈值，控制音频长度 |
| `--min_stop_step` | 5 | 最小生成步数，防止过早截断 |


### 输出

- 16 kHz 单声道 WAV 文件
- 通过停止预测自动截断
- 批量模式按 `audio_id` 字段命名；单条模式输出为 `output.wav`

## 引用

如使用本工作，请引用：

```bibtex
@article{sun2026midashenglmgen,
  title={MiDashengLM-Gen: Unified Audio Scene Generation via LLM-Driven Autoregressive Flow Matching},
  author={Sun, Xingwei and Dinkel, Heinrich and Li, Gang and Mei, Jiahao and Niu, Yadong and Han, Zerui and Jiang, Yuepeng and Zhou, Jiahao and Fan, Lichun and Luan, Jian},
  journal={arXiv preprint},
  eprint={2608.11804},
  archivePrefix={arXiv},
  year={2026}
}
```

## 许可证

本项目基于 [Apache License 2.0](LICENSE) 开源。

<small>

## 使用限制

您对 MiDashengLM-Gen 的使用及由此产生的任何输出、行为或后果承担全部责任，并同意不得将 MiDashengLM-Gen 或其任何衍生版本用于：

- 任何非法、欺诈性或恶意目的，或以任何违反适用法律法规的方式使用；
- 侵犯任何第三方的知识产权、隐私权、人格权或其他合法权利或利益；
- 对任何个人或群体（包括未成年人或其他弱势群体）实施利用、伤害、骚扰、诽谤、非法歧视或其他不当侵害行为；
- 用于任何军事目的或军事应用。

</small>
