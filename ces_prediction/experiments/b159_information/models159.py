"""One extended TCN, equal initialization and shared availability metadata."""
import torch
from torch import nn
import models155 as base

ARMS=('BES','BE','BES_MC','BE_MC','NBI','NBI_BES','NBI_BE')


def signal_mask(x,arm):
    assert arm in ARMS
    out=x.clone()
    if arm=='NBI':out[...,:13]=0
    elif arm in ('BES','BES_MC','NBI_BES'):out[...,9:13]=0
    if arm not in ('BES_MC','BE_MC'):out[...,15:17]=0
    if not arm.startswith('NBI'):
        out[...,19:25]=0;out[...,31:36]=0
    return out


class SensorTCN(base.TCN):
    def __init__(self,dropout,arm):
        super().__init__(dropout);self.arm=arm
        old=self.stem;self.stem=nn.Linear(36,128)
        with torch.no_grad():
            self.stem.weight.zero_();self.stem.weight[:,:15].copy_(old.weight);self.stem.bias.copy_(old.bias)

    def forward(self,x,lengths):return super().forward(signal_mask(x,self.arm),lengths)


def create(arm,seed,config,widths):
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    return SensorTCN(config['dropout'],arm)


def mask_modality(x,arm):return x
def count(model):return base.count(model)
