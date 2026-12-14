"""TFM-Tokenizer adapter (braindecode port of Pradeepkumar et al., ICLR 2026).

Single-channel time-frequency motif tokenizer (VQ-VAE): every EEG channel
is tokenized independently, so any channel count is accepted. Input scaling
is the authors' per-channel 95th-percentile-of-|x| normalization — identical
to the BraindecodeEegAdapter default ``scale_p95``. Windows are 10 s at
200 Hz (2000 samples -> 19 motif tokens per channel, far below
``max_seq_len=1024``).

The released weights (``pretrained/tfm_tokenizer_last.pth`` on
``Jathurshan/TFM-Tokenizer``, MIT) ship under the authors' module names.
braindecode documents the key-rename recipe but ``from_pretrained`` cannot
apply it, so ``load()`` downloads/loads the ``.pth`` and renames keys
itself.

The window embedding is the mean of the L2-normalized pre-quantization
token embeddings over frames and channels, re-normalized to unit length.
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import ModelDependencyError
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

# braindecode.models.tfm_tokenizer docstring: authors' .pth key names ->
# braindecode module names. Order matters; first prefix match wins.
_KEY_RENAMES = {
    "trans_freq_encoder.transformer.": "frequency_encoder.",
    "trans_temporal_encoder.transformer.": "temporal_encoder.",
    "trans_decoder.transformer.": "decoder.",
    "freq_patch_embedding_2_atten.": "frequency_attention.",
    "freq_patch_embedding_2.0.": "frequency_projection.",
    "freq_patch_embedding.": "frequency_patch_embedding.",
    "decoder.": "final_layer.",
    "quantizer.embedding.weight": "quantizer.embed",
    "quantizer.ema_w": "quantizer.embed_avg",
}

_DEFAULT_FILENAME = "pretrained/tfm_tokenizer_last.pth"


class TfmTokenizerAdapter(BraindecodeEegAdapter):
    model_class_name = "TFMTokenizer"
    accept_any_channels = True
    upstream_name = "braindecode/tfm-tokenizer"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import braindecode.models as bd_models
            import torch
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires braindecode and "
                "huggingface_hub. Install the 'braindecode' and 'hf' extras."
            ) from e
        artifact = next((a for a in self.manifest.artifacts if a.repository), None)
        if artifact is None:
            from obrian.core.exceptions import ValidationError

            raise ValidationError(f"Model '{self.manifest.id}' has no checkpoint artifact.")
        filename = artifact.filename or _DEFAULT_FILENAME
        path = self._local_checkpoint(artifact.name, filename)
        if path is None:
            path = hf_hub_download(
                repo_id=artifact.repository,
                filename=filename,
                revision=artifact.revision,
            )
        model = bd_models.TFMTokenizer(sfreq=200, n_times=2000)
        state = torch.load(path, map_location="cpu", weights_only=True)
        renamed = {
            next(
                (new + k[len(old) :] for old, new in _KEY_RENAMES.items() if k.startswith(old)),
                k,
            ): v
            for k, v in state.items()
        }
        renamed["quantizer.inited"] = torch.ones(1)
        model.load_state_dict(renamed)
        model.to(device).eval()
        self._model = model
        self._torch = torch
        self._device = device

    # -- inference ---------------------------------------------------------

    def _forward(self, model, batch, ch_names, locs=None):
        out = model.tokenize(batch)
        b, c = batch.shape[0], batch.shape[1]
        emb = out.embeddings.reshape(b, c, -1, out.embeddings.shape[-1])
        pooled = emb.mean(dim=(1, 2))
        return self._torch.nn.functional.normalize(pooled, p=2, dim=-1)

    # -- helpers -------------------------------------------------------------

    def _local_checkpoint(self, artifact_name: str, filename: str) -> Path | None:
        if self._model_dir is None:
            return None
        path = self._model_dir / "checkpoints" / artifact_name / filename
        return path if path.is_file() else None
