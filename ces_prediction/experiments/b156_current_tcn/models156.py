"""Remove past sensor values while keeping the frozen TCN and timing metadata."""
import torch
import models155 as base


def current_sensors(x,lengths):
    out=x.clone()
    current=torch.arange(x.shape[1],device=x.device)[None,:]==lengths[:,None]-1
    out[...,:13]=out[...,:13]*current[...,None]
    return out


class CurrentTCN(base.TCN):
    def forward(self,x,lengths):
        return super().forward(current_sensors(x,lengths),lengths)


def create(arm,seed,config,widths):
    assert arm=='TCN_current'
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    return CurrentTCN(config['dropout'])


def mask_modality(x,arm):
    assert arm=='TCN_current'
    return x


def count(model):return base.count(model)
