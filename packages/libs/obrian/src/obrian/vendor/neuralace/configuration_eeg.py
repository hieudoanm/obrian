"""Configurations for the EEG codec and the EEG encoder (Hugging Face `trust_remote_code` models)."""
try:
    from transformers import PreTrainedConfig as _Config
except ImportError:  # transformers < 5
    from transformers import PretrainedConfig as _Config

# The 41 scalp sites every model reads, in this order (10-10 names).
SITES = ("C2 CP2 P2 Pz CPz Cz C1 CP1 P1 P3 PO7 P5 TP7 CP5 CP3 C3 PO8 P6 P4 TP8 CP6 CP4 C6 C4 FC6 FC4 FC2 F6 F4 F2 AF4 AF3 F5 F3 F1 Fz "
         "FC5 FC3 FC1 FCz C5").split()


class EEGCodecConfig(_Config):
    """Causal SEANet + transformer codec with a 16-level residual vector quantizer (Mimi-style), for 41-site scalp EEG at 120 Hz.

    One frame covers `hop` = 2 * prod(ratios) samples; at 120 Hz and ratios (2,) that is 30 frames/s. Each RVQ level is 10 bits per
    frame, so the bitrate is 30 x 10 x num_quantizers bit/s (0.3 kbps at 1 level to 4.8 kbps at 16).
    """
    model_type = "eeg_codec"

    def __init__(self, channels=41, dim=256, n_filters=64, ratios=(2,), t_layers=4, t_heads=8, t_ff=1024, context=600,
                 n_q=16, codebook_size=1024, codebook_dim=128, sampling_rate=120, scale_uv=23.2, clip=8.0, **kwargs):
        self.channels, self.dim, self.n_filters, self.ratios = channels, dim, n_filters, list(ratios)
        self.t_layers, self.t_heads, self.t_ff, self.context = t_layers, t_heads, t_ff, context
        self.n_q, self.codebook_size, self.codebook_dim = n_q, codebook_size, codebook_dim
        self.sampling_rate, self.scale_uv, self.clip = sampling_rate, scale_uv, clip
        self.sites = list(SITES)
        super().__init__(**kwargs)

    @property
    def hop(self):
        h = 2
        for r in self.ratios:
            h *= r
        return h

    @property
    def frame_rate(self):
        return self.sampling_rate / self.hop


class EEGEncoderConfig(_Config):
    """Transformer encoder over the codec's continuous latent (30 frames/s). Pretrained HuBERT-style (masked prediction of k-means
    targets) when causal=False, or as a causal model when causal=True. The codec is part of the model, so it takes microvolts."""
    model_type = "eeg_encoder"

    def __init__(self, codec_config=None, hidden_size=768, num_hidden_layers=16, num_attention_heads=12, intermediate_size=3072,
                 max_frames=512, causal=False, chunk_seconds=10.0, max_unchunked_seconds=12.0, classifier_dropout=0.1, **kwargs):
        self.codec_config = codec_config.to_dict() if isinstance(codec_config, EEGCodecConfig) else (codec_config or {})
        self.hidden_size, self.num_hidden_layers = hidden_size, num_hidden_layers
        self.num_attention_heads, self.intermediate_size = num_attention_heads, intermediate_size
        self.max_frames, self.causal = max_frames, causal
        self.chunk_seconds, self.max_unchunked_seconds = chunk_seconds, max_unchunked_seconds
        self.classifier_dropout = classifier_dropout
        super().__init__(**kwargs)

    @property
    def codec(self):
        return EEGCodecConfig(**{k: v for k, v in self.codec_config.items() if k not in ("model_type", "transformers_version", "auto_map",
                                                                                      "architectures", "sites", "dtype", "torch_dtype")})


# The EEG-LLM reads 19 sites of the 10-20 system (this order); each is placed on its nearest site of the 41-site montage.
TARGET_1020 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
SITE_41 = {"Fp1": "AF3", "Fp2": "AF4", "F7": "F5", "F3": "F3", "Fz": "Fz", "F4": "F4", "F8": "F6", "T7": "TP7", "C3": "C3", "Cz": "Cz",
           "C4": "C4", "T8": "TP8", "P7": "P5", "P3": "P3", "Pz": "Pz", "P4": "P4", "P8": "P6", "O1": "PO7", "O2": "PO8"}


class EEGLLMConfig(_Config):
    """EEG -> JSON language model: the frozen EEG encoder (with its codec), a layer-mix + MLP adapter, and a causal LLM (Qwen3-1.7B with
    the trained LoRA merged in). EEG enters as `eeg_token` placeholders, 12.5 per second, replaced by adapter outputs."""
    model_type = "eeg_llm"

    def __init__(self, encoder_config=None, llm_config=None, eeg_token="<|eeg_pad|>", eeg_token_id=None, uv_per_unit=23.2,
                 input_rate=100, tokens_per_second=12.5, **kwargs):
        self.encoder_config = encoder_config.to_dict() if isinstance(encoder_config, EEGEncoderConfig) else (encoder_config or {})
        self.llm_config = llm_config.to_dict() if hasattr(llm_config, "to_dict") else (llm_config or {})
        self.eeg_token, self.eeg_token_id = eeg_token, eeg_token_id
        self.uv_per_unit, self.input_rate, self.tokens_per_second = uv_per_unit, input_rate, tokens_per_second
        self.target_sites = list(TARGET_1020)
        self.site_map = [SITES.index(SITE_41[t]) for t in TARGET_1020]
        super().__init__(**kwargs)

    @property
    def encoder(self):
        skip = ("model_type", "transformers_version", "auto_map", "architectures", "dtype", "torch_dtype")
        return EEGEncoderConfig(**{k: v for k, v in self.encoder_config.items() if k not in skip})
