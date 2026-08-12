import torch
import torch.nn as nn
from einops import rearrange
import torchaudio
from .vocoder.vocos import VocosModel
from .vocoder.modules import ConvNeXtBlock


class VocosMelSpec(torch.nn.Module):
    def __init__(self, sample_rate=16000, n_fft=1024, hop_length=256, n_mels=100, padding="center"):
        super().__init__()
        if padding not in ["center", "same"]:
            raise ValueError("Padding must be 'center' or 'same'.")
        self.padding = padding
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            center=padding == "center",
            power=1,
        )

    def forward(self, audio, **kwargs):
        if self.padding == "same":
            pad = self.mel_spec.win_length - self.mel_spec.hop_length
            audio = torch.nn.functional.pad(audio, (pad // 2, pad // 2), mode="reflect")
        mel = self.mel_spec(audio)
        return torch.log(torch.clip(mel, min=1e-7))


class DashengTokenizerEncoder(torch.nn.Module):
    def __init__(
        self,
        *args,
        n_mels_patch: int = 100,
        hop_length: int = 160,
        **kwargs,
    ):
        super().__init__()
        try:
            from lemonstore import create_model
        except ImportError as e:
            raise ImportError(
                "lemonstore is required for audio encoding. "
                "For inference-only usage, use DashengTokenizer.from_config(skip_encoder=True) "
                "to bypass this dependency."
            ) from e
        self.model = create_model(*args, **kwargs, pooling=None, eval_avg="cat")
        self.embed_dim: int = int(self.model.embed_dim)
        self.model.outputlayer = torch.nn.Identity()
        self.front_end = VocosMelSpec(hop_length=hop_length, n_mels=n_mels_patch)
        self.patch_embed = torch.nn.Conv2d(
            1, self.model.embed_dim, (n_mels_patch, 4), (n_mels_patch, 4)
        )
        self.norm = torch.nn.LayerNorm(self.model.embed_dim)

    def forward(
        self,
        input: torch.Tensor,
        input_length: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            semantic_emb = self.model(input, input_length)

        mel = self.front_end(input).unsqueeze(1)
        mel_emb = self.patch_embed(mel)
        acoustic_emb = rearrange(mel_emb, "b c f t -> b (f t) c")
        acoustic_emb = self.norm(acoustic_emb)
        semantic_emb = semantic_emb[:, : acoustic_emb.shape[1], :]
        emb = semantic_emb + acoustic_emb
        if input_length is not None:
            input_length = input_length + self.model.n_fft
            scaled_lengths = (
                (1 + (input_length - self.model.n_fft) / self.model.hop_size) // 4
            ).long()
            max_length = torch.max(scaled_lengths)
            emb = emb[:, :max_length, :]
        return emb


class DashengTokenizer(torch.nn.Module):
    def __init__(
        self,
        encoder_type: str = "audiotransformer_base.dasheng.10s",
        encoder_params: dict | None = None,
        target_nmels: int = 100,
        decoder_embed_dim: int = 768,
        decoder_depth: int = 8,
        decoder_intermediate_size: int = 1536,
        istft_n_fft: int = 1280,
        istft_hop: int = 320,
        upsample_tokens: int = 1,
    ) -> None:
        super().__init__()
        encoder_params = encoder_params or {}
        encoder = DashengTokenizerEncoder(encoder_type, **encoder_params)
        self.encoder = encoder
        self.n_mels = target_nmels
        self.upsampler = None
        if upsample_tokens > 1:
            self.upsampler = torch.nn.ConvTranspose1d(
                encoder.embed_dim, encoder.embed_dim, kernel_size=upsample_tokens, stride=upsample_tokens
            )
        self.decoder = VocosModel(
            input_channels=encoder.embed_dim,
            hidden_dim=decoder_embed_dim,
            intermediate_dim=decoder_intermediate_size,
            vocos_istft_hop=istft_hop,
            vocos_n_fft=istft_n_fft,
            num_layers=decoder_depth,
        )

    @classmethod
    def from_config(cls, config=None, skip_encoder=True):
        """Create model architecture without loading any weights.

        Args:
            config: dict with tokenizer architecture params. If None, uses default config.
            skip_encoder: if True, skip encoder creation (not needed for inference).
                          This avoids the optional lemonstore dependency.
        """
        default_config = {
            "target_nmels": 100,
            "decoder_embed_dim": 768,
            "decoder_depth": 8,
            "decoder_intermediate_size": 1536,
            "istft_n_fft": 1280,
            "istft_hop": 320,
            "upsample_tokens": 2,
        }
        if config is not None:
            default_config.update(config)
        config = default_config

        if not skip_encoder:
            return cls(**config)

        # Create only upsampler + decoder (no encoder, no optional lemonstore dependency)
        embed_dim = 768  # Fixed for audiotransformer_base
        inst = cls.__new__(cls)
        nn.Module.__init__(inst)
        inst.encoder = None
        inst.n_mels = config["target_nmels"]

        upsample_tokens = config["upsample_tokens"]
        if upsample_tokens > 1:
            inst.upsampler = nn.ConvTranspose1d(
                embed_dim, embed_dim, kernel_size=upsample_tokens, stride=upsample_tokens
            )
        else:
            inst.upsampler = None

        inst.decoder = VocosModel(
            input_channels=embed_dim,
            hidden_dim=config["decoder_embed_dim"],
            intermediate_dim=config["decoder_intermediate_size"],
            vocos_istft_hop=config["istft_hop"],
            vocos_n_fft=config["istft_n_fft"],
            num_layers=config["decoder_depth"],
        )
        return inst

    @classmethod
    def from_checkpoint(cls, checkpoint: str):
        dump = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model_parameters = dump["model"]
        config = dump['config']
        inst = cls(**config['model_args'])
        inst.load_state_dict(model_parameters, strict=True)
        inst = inst.eval()
        return inst

    @torch.no_grad()
    def encode(self, x: torch.Tensor, x_lengths=None) -> torch.Tensor:
        return self.encoder(x, x_lengths)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.upsampler is not None:
            z = self.upsampler(z.transpose(-2, -1)).transpose(-2, -1)
        output = self.decoder(z.transpose(-2, -1))
        return output

    @torch.no_grad()
    def forward(self, x, x_lengths=None):
        z = self.encode(x, x_lengths)
        return self.decode(z)
