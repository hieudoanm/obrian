"""timm replicas — exact parameter names so upstream checkpoints load unchanged."""

import torch
import torch.nn as nn


def trunc_normal_(tensor, mean=0.0, std=0.02, a=-0.02, b=0.02):
    """timm ``trunc_normal_`` replica (defaults match the upstream call sites)."""
    with torch.no_grad():
        return tensor.normal_(mean, std).clamp_(a, b)


class DropPath(nn.Module):
    """timm ``DropPath`` replica — identity in eval mode."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class Mlp(nn.Module):
    """timm ``layers.Mlp`` replica: fc1 -> act -> drop1 -> norm -> fc2 -> drop2."""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, norm_layer=None, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        return self.drop2(x)
