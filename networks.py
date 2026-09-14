import math
import numpy as np
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from braindecode.modules import Conv2dWithConstraint, LinearWithConstraint

# Single-Layer Expansion Convolution Block

class DBConv(nn.Module):

    def __init__(
            self,
            nCh: int,
            F1: int,
            C1: int,
            C2: int,
            D: int,
            P1: int,
            P2: int,
            Pc: float,
            d1: int,
            use_depthwise: bool = False,
    ):
        super().__init__()

        pad_c1 = C1 // 2
        pad_c2 = ((C2 - 1) * d1) // 2

        if use_depthwise:
            expansion_layer = nn.Sequential(
                nn.Conv2d(
                    F1 * D, F1 * D, (1, C2), dilation=(1, d1), padding=(0, pad_c2), groups=F1 * D, bias=False
                ),
                nn.BatchNorm2d(F1 * D),
                nn.ELU(),
                nn.Conv2d(F1 * D, F1, (1, 1), bias=False),
                nn.BatchNorm2d(F1),
                nn.ELU(),
            )
        else:
            expansion_layer = nn.Sequential(
                nn.Conv2d(
                    F1 * D, F1, (1, C2), dilation=(1, d1), padding=(0, pad_c2), bias=False
                ),
                nn.BatchNorm2d(F1),
                nn.ELU(),
            )


        self.block = nn.Sequential(

            nn.Conv2d(1, F1, (1, C1), padding=(0, pad_c1), bias=False),
            nn.BatchNorm2d(F1),

            Conv2dWithConstraint(F1, F1 * D, (nCh, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),

            nn.AvgPool2d((1, P1)),
            nn.Dropout(Pc),

            expansion_layer,

            nn.AvgPool2d((1, P2)),
        )

        self.rearrange = Rearrange("b d 1 t -> b t d")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rearrange(self.block(x))

# Classification Head

class ClsHead(nn.Module):
    def __init__(self, in_dim: int, cls: int):
        super().__init__()
        self.fc = LinearWithConstraint(in_dim, cls, max_norm=0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))

# DBRFNet Main Architecture

class DBRFNet(nn.Module):
    def __init__(
            self,
            n_chans: int = 22,
            n_times: int = 1000,
            n_outputs: int = 4,
            F1: list = [16, 16],
            C1: list = [64, 32],
            C2: list = [16, 16],
            D: int = 2,
            P1: int = 4,
            P2: int = 8,
            Pc: float = 0.3,
            d1: list = [3, 1],
            use_depthwise: bool = False,   ):
        super().__init__()

        self.ensure_dim = Rearrange("b c t -> b 1 c t")

        self.branches = nn.ModuleList([
            DBConv(
                nCh=n_chans,
                F1=F1[i],
                C1=C1[i],
                C2=C2[i],
                D=D,
                P1=P1,
                P2=P2,
                Pc=Pc,
                d1=d1[i],
                use_depthwise=use_depthwise,
            )
            for i in range(len(F1))
        ])

        seq_len = math.floor(n_times / (P1 * P2))
        d_model = F1[0]

        self.norm = nn.LayerNorm([seq_len, d_model])
        self.act = nn.GELU()
        self.dropout = nn.Dropout(Pc)
        self.head = ClsHead(seq_len * d_model, n_outputs)

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ensure_dim(x)
        x = sum(branch(x) for branch in self.branches)
        x = self.norm(x)
        x = self.act(x)
        x = self.dropout(x)
        return x

    def get_feature(self, x: torch.Tensor) -> torch.Tensor:
        return self._extract_features(x).flatten(1)

    def get_all_spatial_kernels(self) -> list:
        branch_kernels = []
        for branch in self.branches:
            spatial_conv = None
            for layer in branch.block:
                if isinstance(layer, Conv2dWithConstraint):
                    spatial_conv = layer
                    break

            if spatial_conv is None:
                raise RuntimeError("Conv2dWithConstraint layer not found in the DBConv module.")

            weight = spatial_conv.weight.detach().cpu().squeeze()
            branch_kernels.append(weight.numpy())

        return branch_kernels

    def get_branch_pattern(self, mode: str = "topk", topk: int = 5) -> list:
        patterns = []
        kernels = self.get_all_spatial_kernels()

        for filt in kernels:
            norms = np.linalg.norm(filt, axis=1)

            if mode == "best":
                pattern = filt[np.argmax(norms)]
            elif mode == "mean":
                pattern = filt.mean(axis=0)
            elif mode == "topk":
                idx = np.argsort(norms)[-topk:]
                pattern = filt[idx].mean(axis=0)
            else:
                raise ValueError("mode 必须为 'best', 'mean' 或 'topk'")

            patterns.append(pattern)

        return patterns

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._extract_features(x)
        return self.head(x)
