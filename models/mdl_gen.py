"""MiDashengLM Audio Generation Model - Inference Only.

Next-token prediction model with Flow Matching + Qwen3 LLM + Dasheng Audio Tokenizer.
No external checkpoint files (audio_tokenizer_ckpt, pretrained_mdl_ckpt) required.
Only llm_model (HuggingFace model name) is needed for LLM architecture + tokenizer.
All model weights are loaded from the fine-tuned checkpoint's state_dict.
"""

import math
import os

import torch
import torch.nn as nn
from tqdm import tqdm

from .audiotokenizers import DashengTokenizer
from .flowmatching.flowloss import FlowLoss
from .mdl_modules.mdl import DashengQwen3Model

# Default DashengTokenizer architecture config (shared across all known checkpoints)
DEFAULT_TOKENIZER_CONFIG = {
    "target_nmels": 100,
    "decoder_embed_dim": 768,
    "decoder_depth": 8,
    "decoder_intermediate_size": 1536,
    "istft_n_fft": 1280,
    "istft_hop": 320,
    "upsample_tokens": 2,
}


class MDL_NTP(nn.Module):
    """Next token prediction model for audio generation (inference only).

    Architecture is fully determined by numeric config params (seq_len, llm_emb_dim, etc.)
    plus llm_model (HuggingFace model name for Qwen3 tokenizer + architecture).
    Requires network access to load Qwen3 tokenizer/config from HuggingFace
    (or a local HuggingFace cache). Weights loaded externally via model.load_state_dict().
    """

    def __init__(
        self,
        seq_len=500,
        audio_emb_size=768,
        llm_emb_dim=2048,
        target_emb_dim=768,
        flow_dit_width=2048,
        flow_dit_depth=16,
        flow_dit_heads=8,
        flow_dit_mlp_ratio=4.0,
        cfg_trainable=1,
        print_param_summary=False,
        llm_model="Qwen/Qwen3-1.7B",
        **kwargs,  # absorb any extra checkpoint args
    ):
        super().__init__()
        self.audio_emb_size = audio_emb_size
        self.llm_emb_dim = llm_emb_dim
        self.target_emb_dim = target_emb_dim
        self.patch_size = 5  # Down-sampling rate (audio projector subsample factor)
        self.block_size = 640 * self.patch_size
        self.seq_len = seq_len
        self.flow_dit_width = flow_dit_width
        self.flow_dit_depth = flow_dit_depth
        self.flow_dit_heads = flow_dit_heads
        self.flow_dit_mlp_ratio = flow_dit_mlp_ratio
        self.cfg_trainable = cfg_trainable

        ## 1. DashengTokenizer (upsampler + decoder only, no encoder)
        audio_tokenizer = DashengTokenizer.from_config(
            config=DEFAULT_TOKENIZER_CONFIG, skip_encoder=True
        )
        self.audio_upsampler = audio_tokenizer.upsampler
        self.audio_decoder = audio_tokenizer.decoder

        ## 2. MDL decoder (Qwen3 LLM + audio projector, architecture only)
        mdl_config = {
            "audio_encoder": "DashengTokenizer",
            "audio_encoder_args": {"pretrained_from": None},  # dummy encoder
            "text_model": llm_model,
            "subsample_factor": 5,
            "disable_think": True,
        }
        self.mdl_model = DashengQwen3Model(**mdl_config)
        # NOTE: No load_state_dict here — weights loaded externally

        ## 3. Flow Loss (DiT for sampling)
        self.flowloss = FlowLoss(
            z_channels=self.target_emb_dim,
            llm_cond_dim=self.llm_emb_dim,
            hidden_size=self.flow_dit_width,
            depth=self.flow_dit_depth,
            num_heads=self.flow_dit_heads,
            mlp_ratio=self.flow_dit_mlp_ratio,
            cfg_trainable=self.cfg_trainable,
        )

        ## 4. Stop Head
        self.stop_head = nn.Linear(self.llm_emb_dim, 2, bias=True)

        if print_param_summary:
            self._print_param_summary()

        # Prompt template
        self._template_prefix = "<|im_start|>user\n"
        self._template_middle = (
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|im_end|>\n"
        )
        self._template_suffix = "\n<|audio_bos|>"

    def _print_param_summary(self):
        """Print model parameter summary."""
        total_params = sum(p.numel() for p in self.parameters())
        print(f"{'=' * 50}")
        print(f"Total parameters: {total_params / 1e6:.1f}M")
        print(f"{'=' * 50}")

    @property
    def device(self):
        return next(self.parameters()).device

    def _prepare_prompt(self, bsz, task_prompts=None, texts=None):
        """Build prompt strings for the model."""
        prompts = [
            f"{self._template_prefix}{task_prompts[i]}{self._template_middle}{texts[i]}{self._template_suffix}"
            for i in range(bsz)
        ]
        return prompts

    @torch.inference_mode()
    def sample_tokens_with_cache(
        self, prompts, texts, num_iter=None, cfg=1.0, quiet=False
    ):
        """Generate audio tokens autoregressively with KV cache.

        Args:
            prompts: list[str] - task prompts (e.g. ["Audio Generation"] * batch_size)
            texts: list[str] - text descriptions for audio generation
            num_iter: int - number of autoregressive steps (default: seq_len / patch_size)
            cfg: float - classifier-free guidance scale
            quiet: bool - disable progress bar

        Returns:
            audio_samples: [B, T] - generated audio waveforms (16kHz)
            stop_probs: [B, num_iter] - stop probabilities per step
        """
        bsz = len(prompts)
        # prompt embeddings
        prompt_text = self._prepare_prompt(bsz, task_prompts=prompts, texts=texts)
        prompt_text_tokens, prompt_text_masks = self.mdl_model.get_tokens(
            prompt_text, padding=True
        )
        prompt_text_embeds = self.mdl_model.token_embed(prompt_text_tokens)

        # generate latents
        if num_iter is None:
            num_iter = math.ceil(self.seq_len / self.patch_size)
        seq_len = num_iter * self.patch_size
        latent_history = torch.zeros(
            [bsz, self.patch_size, self.target_emb_dim], device=self.device
        )
        sampled_embeds = torch.zeros(
            [bsz, seq_len, self.target_emb_dim], device=self.device
        )
        stop_probs = torch.zeros([bsz, num_iter], device=self.device)

        for step in tqdm(
            list(range(num_iter)),
            disable=quiet,
            position=1,
            leave=False,
            desc="Sampling",
        ):
            if step == 0:
                input_embeds = prompt_text_embeds
                input_mask = prompt_text_masks.bool()
                decoder_output = self.mdl_model.decoder.model(
                    inputs_embeds=input_embeds,
                    attention_mask=input_mask,
                    use_cache=True,
                    return_dict=True,
                )
            else:
                input_mask = torch.cat(
                    [input_mask.bool(), target_audio_masks.bool()], dim=1
                )
                decoder_output = self.mdl_model.decoder.model(
                    inputs_embeds=target_audio_embeds,
                    attention_mask=input_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
            past_key_values = decoder_output.past_key_values
            z_diff = decoder_output.last_hidden_state[:, -1:, :]

            sampled_token_latent, _ = self.flowloss.sample(
                z_diff, latent_history, cfg, self.patch_size
            )
            sampled_token_latent = sampled_token_latent.reshape(
                bsz, -1, self.target_emb_dim
            )
            latent_history = sampled_token_latent

            target_audio_embeds, target_audio_masks = self.mdl_model.audio_projector(
                sampled_token_latent
            )
            sampled_embeds[
                :, step * self.patch_size : (step + 1) * self.patch_size, :
            ] = sampled_token_latent

            pred_stop_probs = (
                self.stop_head(z_diff).squeeze(1).softmax(dim=-1)[:, 1]
            )
            stop_probs[:, step] = pred_stop_probs

        audio_samples = self.audio_decoder(
            self.audio_upsampler(sampled_embeds.transpose(-2, -1))
        )

        return audio_samples, stop_probs
