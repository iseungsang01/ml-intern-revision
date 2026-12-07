"""Fresh, parameter-matched networks; no historical checkpoint imports."""
import torch
from torch import nn
from torch.nn import functional as F


def last(x, lengths):
    return x[torch.arange(len(x), device=x.device), lengths-1]


class Residual(nn.Module):
    def __init__(self, dilation, dropout):
        super().__init__()
        self.norm=nn.LayerNorm(128)
        self.conv=nn.Conv1d(128,128,3,dilation=dilation)
        self.dilation=dilation
        self.drop=nn.Dropout(dropout)

    def forward(self,x):
        z=F.gelu(self.norm(x)).transpose(1,2)
        return x+self.drop(F.gelu(self.conv(F.pad(z,(2*self.dilation,0))).transpose(1,2)))


class TCN(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.stem=nn.Linear(15,128)
        self.blocks=nn.Sequential(*(Residual(d,dropout) for d in (1,2,4,8,16,32)))
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))

    def forward(self,x,lengths):
        return self.head(last(self.blocks(F.gelu(self.stem(x))),lengths)).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self,width,dropout):
        super().__init__()
        self.core=nn.LSTM(15,width,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,1))

    def forward(self,x,lengths):
        h,_=self.core(x)
        return self.head(last(h,lengths)).squeeze(-1)


class MixerBlock(nn.Module):
    def __init__(self,width,dropout):
        super().__init__()
        self.n1=nn.LayerNorm(width);self.n2=nn.LayerNorm(width)
        self.time=nn.Sequential(nn.Linear(127,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,127))
        self.feature=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*width,width))

    def forward(self,x):
        x=x+self.time(self.n1(x).transpose(1,2)).transpose(1,2)
        return x+self.feature(self.n2(x))


class Mixer(nn.Module):
    def __init__(self,width,dropout):
        super().__init__();self.stem=nn.Linear(15,width)
        self.blocks=nn.Sequential(*(MixerBlock(width,dropout) for _ in range(4)))
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.GELU(),nn.Linear(64,1))

    def forward(self,x,lengths):
        # All entries are at/before this query; the remainder is marked padding.
        return self.head(last(self.blocks(F.gelu(self.stem(x))),lengths)).squeeze(-1)


class Snapshot(nn.Module):
    def __init__(self,width,dropout):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(15,width),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(width,width),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))

    def forward(self,x,lengths):
        return self.net(last(x,lengths)).squeeze(-1)


def count(model):
    return sum(p.numel() for p in model.parameters())


def dimensions(dropout):
    target=count(TCN(dropout));result={}
    for name,cls in [('LSTM',LSTM),('Mixer',Mixer),('Snapshot',Snapshot)]:
        choices=range(64,513,8) if name!='Mixer' else range(32,193,8)
        width=min(choices,key=lambda w:abs(count(cls(w,dropout))-target))
        result[name]=width
    return result


def create(arm,seed,config,widths):
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    if arm.startswith('TCN'):return TCN(config['dropout'])
    return {'LSTM':LSTM,'Mixer':Mixer,'Snapshot':Snapshot}[arm](widths[arm],config['dropout'])


def mask_modality(x,arm):
    if arm not in ('TCN_BES','TCN_ECEI'):return x
    x=x.clone()
    if arm=='TCN_BES':x[...,9:13]=0
    else:x[...,:9]=0
    return x
