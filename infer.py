"""MiDashengLM Audio Generation - Inference Script.

Generate audio from text descriptions using a pre-trained checkpoint.
Requires network access to load Qwen3 tokenizer/config from HuggingFace
(or a local HuggingFace cache).

Usage:
    # Single text inference (checkpoint auto-downloaded from Zenodo on first run)
    python infer.py --text "A cafe with jazz music playing"

    # With explicit checkpoint path
    python infer.py --resume checkpoint.pth --text "A cafe with jazz music playing"

    # Batch inference from JSONL file
    python infer.py --resume checkpoint.pth --input_list captions.jsonl --output_dir ./output
"""

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from models.mdl_gen import MDL_NTP

ZENODO_CHECKPOINT_URL = "https://zenodo.org/records/21452566/files/DashengLM-Gen-checkpoint.pth?download=1"
DEFAULT_CACHE_DIR = os.path.expanduser("~/.cache/midashenglm-gen")


def download_checkpoint():
    """Download checkpoint from Zenodo if not already cached."""
    os.makedirs(DEFAULT_CACHE_DIR, exist_ok=True)
    checkpoint_path = os.path.join(DEFAULT_CACHE_DIR, "DashengLM-Gen-checkpoint.pth")
    if not os.path.exists(checkpoint_path):
        print("Downloading checkpoint from Zenodo (~11.5GB), this may take a while...")
        torch.hub.download_url_to_file(ZENODO_CHECKPOINT_URL, checkpoint_path, progress=True)
        print(f"Checkpoint saved to: {checkpoint_path}")
    else:
        print(f"Using cached checkpoint: {checkpoint_path}")
    return checkpoint_path


def parse_cli_overrides(remaining):
    """Parse --key value pairs from remaining CLI args."""
    overrides = {}
    i = 0
    while i < len(remaining):
        arg = remaining[i]
        if arg.startswith('--'):
            key = arg[2:]
            if i + 1 < len(remaining) and not remaining[i + 1].startswith('--'):
                val = remaining[i + 1]
                try:
                    val = int(val)
                except ValueError:
                    try:
                        val = float(val)
                    except ValueError:
                        if val.lower() in ('true', 'false'):
                            val = val.lower() == 'true'
                overrides[key] = val
                i += 2
            else:
                overrides[key] = True
                i += 1
        else:
            i += 1
    return overrides


def load_model(args, device, state_dict, quiet=False):
    """Load model: create architecture from config, then load weights from checkpoint.

    Only requires llm_model (HuggingFace model name) for LLM architecture.
    No audio_tokenizer_ckpt or pretrained_mdl_ckpt needed.
    """
    model = MDL_NTP(
        seq_len=args.seq_len,
        audio_emb_size=args.audio_emb_size,
        llm_emb_dim=args.llm_emb_dim,
        target_emb_dim=args.target_emb_dim,
        flow_dit_width=args.flow_dit_width,
        flow_dit_depth=args.flow_dit_depth,
        flow_dit_heads=args.flow_dit_heads,
        flow_dit_mlp_ratio=args.flow_dit_mlp_ratio,
        cfg_trainable=args.cfg_trainable,
        llm_model=args.llm_model,
        print_param_summary=False,
    ).to(device)

    # Load weights from converted checkpoint
    print(f"Loading weights from: {args.resume}")
    model.load_state_dict(state_dict, strict=False)
    del state_dict
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model = model.to(torch.float32)
    model.eval()
    return model


def infer_batch(model, texts, args, quiet=False):
    """Run inference on a batch of texts.

    Returns:
        list of audio numpy arrays
    """
    task_prompt = ["Audio Generation"] * len(texts)

    with torch.inference_mode():
        sampled_audios, stop_probs = model.sample_tokens_with_cache(
            prompts=task_prompt, texts=texts, cfg=args.eval_cfg, quiet=quiet
        )

    sampled_audios = sampled_audios.detach().cpu().numpy()
    stop_probs_np = stop_probs.detach().cpu().numpy()
    block_size = model.block_size

    results = []
    for j in range(len(texts)):
        stop_indices = np.where(stop_probs_np[j] > args.stop_threshold)[0]
        if len(stop_indices) > 0:
            if stop_indices[0] < args.min_stop_step:
                stop_indices[0] = args.min_stop_step
            audio_len = stop_indices[0] * block_size
            output_audio = sampled_audios[j, :audio_len]
        else:
            output_audio = sampled_audios[j, :]
        results.append(output_audio)

    return results


def main():
    parser = argparse.ArgumentParser(description="MiDashengLM Audio Generation Inference")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pth). If not provided, downloads from Zenodo automatically.")
    parser.add_argument("--text", type=str, default=None, help="Single text input for generation")
    parser.add_argument("--input_list", type=str, default=None, help="JSONL file with batch inputs")
    parser.add_argument("--output_dir", type=str, default="./output", help="Output directory for wav files")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size (default: from checkpoint)")
    parser.add_argument("--eval_cfg", type=float, default=None, help="Classifier-free guidance scale")
    parser.add_argument("--seq_len", type=int, default=None, help="Max sequence length (audio tokens)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--stop_threshold", type=float, default=None, help="Stop probability threshold for audio truncation (default: 0.5)")
    parser.add_argument("--min_stop_step", type=int, default=None, help="Minimum generation steps before stopping (default: 5)")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress bar")

    cli_args, remaining = parser.parse_known_args()
    overrides = parse_cli_overrides(remaining)

    # Download checkpoint from Zenodo if not provided
    if cli_args.resume is None:
        cli_args.resume = download_checkpoint()

    # Load config from checkpoint
    print(f"Loading checkpoint config: {cli_args.resume}")
    ckpt = torch.load(cli_args.resume, map_location="cpu", weights_only=False)
    cfg = vars(ckpt["args"])
    state_dict = ckpt["model"]
    del ckpt
    cfg["resume"] = cli_args.resume

    # Apply CLI overrides
    if cli_args.batch_size is not None:
        cfg["batch_size"] = cli_args.batch_size
    if cli_args.eval_cfg is not None:
        cfg["eval_cfg"] = cli_args.eval_cfg
    if cli_args.seq_len is not None:
        cfg["seq_len"] = cli_args.seq_len
    if cli_args.stop_threshold is not None:
        cfg["stop_threshold"] = cli_args.stop_threshold
    if cli_args.min_stop_step is not None:
        cfg["min_stop_step"] = cli_args.min_stop_step
    cfg["output_dir"] = cli_args.output_dir
    cfg.update(overrides)

    # Defaults
    cfg.setdefault("eval_cfg", 2.0)
    cfg.setdefault("batch_size", 16)
    cfg.setdefault("stop_threshold", 0.5)
    cfg.setdefault("min_stop_step", 5)

    args = SimpleNamespace(**cfg)

    # Setup
    torch.manual_seed(cli_args.seed)
    np.random.seed(cli_args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    model = load_model(args, device, state_dict, quiet=cli_args.quiet)

    # Determine input mode
    if cli_args.text:
        # Single text mode
        print(f"Generating audio for: {cli_args.text[:100]}...")
        results = infer_batch(model, [cli_args.text], args, quiet=cli_args.quiet)
        output_path = os.path.join(args.output_dir, "output.wav")
        sf.write(output_path, results[0], 16000, format="wav")
        print(f"Saved: {output_path} ({len(results[0]) / 16000:.1f}s)")

    elif cli_args.input_list:
        # Batch mode from JSONL
        if not os.path.exists(cli_args.input_list):
            raise FileNotFoundError(f"File not found: {cli_args.input_list}")
        print(f"Loading input list: {cli_args.input_list}")

        with open(cli_args.input_list, "r", encoding="utf-8") as f:
            audio_items = [json.loads(line) for line in f if line.strip()]

        # Detect key name
        if not audio_items:
            raise ValueError(f"No valid entries found in: {cli_args.input_list}")
        key_name = "caption" if "caption" in audio_items[0] else "content"

        print(f"Total samples: {len(audio_items)}, batch_size: {args.batch_size}")

        inference_cnt = 0
        inference_nums = len(audio_items)

        while inference_cnt < inference_nums:
            bs = min(args.batch_size, inference_nums - inference_cnt)
            texts = [audio_items[i][key_name] for i in range(inference_cnt, inference_cnt + bs)]
            file_names = [audio_items[i]["audio_id"] for i in range(inference_cnt, inference_cnt + bs)]
            inference_cnt += bs

            results = infer_batch(model, texts, args, quiet=cli_args.quiet)

            for j, name in enumerate(file_names):
                output_path = os.path.join(args.output_dir, f"{name}.wav")
                sf.write(output_path, results[j], 16000, format="wav")

        print(f"Done! Generated {inference_nums} files in {args.output_dir}")

    else:
        parser.error("Must provide either --text or --input_list")


if __name__ == "__main__":
    main()
