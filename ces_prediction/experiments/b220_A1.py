"""B220 A1. Fail closed on prediction mismatch."""
import torch
import numpy as np
import b217


@torch.no_grad()
def verify(path,arm,seed,x,ref,p):
    net = b217.Experts(arm,seed)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    net.eval().cuda()
    z = torch.cat([net(batch)[0] for batch in x.split(256)]).cpu().numpy().astype(float)
    np.testing.assert_allclose(z*ref["sd"]+ref["mean"],p,rtol=1e-4,atol=.05)
    return net

