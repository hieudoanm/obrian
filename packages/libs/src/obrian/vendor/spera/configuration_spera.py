"""Optional Transformers configuration; native training uses EEGModelConfig."""
from __future__ import annotations

from dataclasses import fields

from transformers import PretrainedConfig

from .config import EEGModelConfig


class SperaConfig(PretrainedConfig):
    model_type = "spera"
    attribute_map = {
        "hidden_size": "d_model",
        "num_attention_heads": "n_heads",
        "num_hidden_layers": "n_layers",
    }

    def __init__(self, evaluation_preprocessing=None, **kwargs):
        for alias, name in self.attribute_map.items():
            if alias in kwargs:
                value = kwargs.pop(alias)
                if name in kwargs and kwargs[name] != value:
                    raise ValueError(f"Conflicting {alias} and {name}")
                kwargs[name] = value
        native = EEGModelConfig(**{
            field.name: kwargs.pop(field.name)
            for field in fields(EEGModelConfig) if field.name in kwargs
        })
        super().__init__(**kwargs)
        for name, value in native.to_dict().items():
            setattr(self, name, value)
        # Metadata only: forward expects already-preprocessed EEG/coordinates.
        self.evaluation_preprocessing = evaluation_preprocessing

    def to_eeg_config(self):
        return EEGModelConfig(**{
            field.name: getattr(self, field.name) for field in fields(EEGModelConfig)
        })


SperaConfig.register_for_auto_class("AutoConfig")
