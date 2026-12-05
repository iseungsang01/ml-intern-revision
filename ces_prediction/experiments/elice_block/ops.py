"""Same causal model and TBPTT boundaries; vectorize exogenous rows only."""
import torch
from torch.nn import functional as F


def chunk_forward(model,x,state):
    # x: time,batch,features; no target or future-of-block data accepted.
    steps,batch,_=x.shape
    if not hasattr(model,'blocks'):
        h,state=model.recurrent(x.transpose(0,1),state)
        return model.readout(h).squeeze(-1).transpose(0,1),state
    width=model.stem.out_features
    # Original order is timestep -> block. Native dropout receives identical shapes.
    masks=[[] for _ in model.blocks]
    for _ in range(steps):
        for i,block in enumerate(model.blocks):masks[i].append(block.dropout(x.new_ones((batch,width))))
    h=F.gelu(model.stem(x));next_state=[]
    if state is None:state=[None]*len(model.blocks)
    for block,cache,mm in zip(model.blocks,state,masks):
        z=F.gelu(block.norm(h)).permute(1,2,0)
        if cache is None:cache=z.new_zeros((batch,width,block.history))
        window=torch.cat((cache,z),dim=-1)
        taps=window.unfold(-1,block.history+1,1)[...,::block.dilation]
        assert taps.shape==(batch,width,steps,3)
        value=F.linear(taps.permute(2,0,1,3).reshape(steps*batch,-1),block.conv.weight.reshape(width,-1),block.conv.bias).reshape(steps,batch,width)
        h=h+F.gelu(value)*torch.stack(mm)
        next_state.append(window[:,:,-block.history:])
    return model.heads(h)[...,0],tuple(next_state)


def transform(code):
    marker='                    out,state=model.forward_step(x,state)'
    assert code.count(marker)==1
    feedback="x[:,16]=torch.where" in code
    condition="policy=='ZERO'" if feedback else 'True'
    new="                    if "+condition+":\n                        if j%32==0:chunk_output,state=chunk_forward(model,packed['x'][j:j+32],state)\n                        out=chunk_output[j%32]\n                    else:\n                        out,state=model.forward_step(x,state)"
    return code.replace(marker,new)
