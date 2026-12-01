"""Causal grid/feature adapters and hash-qualified frozen checkpoints."""
import common133 as C
import numpy as np,torch,joblib
import data116,models116,models119,model105

class Context:
    def __init__(self):
        self.ctx=C.P.SF.Ctx();self.R=self.ctx.R
        self.G=C.P.SF.K.grid_lean(('time','ti','fast','seg','off','fidx','grow'))
        self.lookup=np.full(len(self.G['time']),-1,dtype='int64');self.lookup[self.R['gi']]=np.arange(len(self.R['gi']))
        frames=C.ROOT/'data/.b78/frames.npz'
        self.frame=np.load(frames,allow_pickle=False)['fr'];assert len(self.frame)==len(self.lookup)
        self.receipts={frames.relative_to(C.ROOT).as_posix():C.sha(frames)}
        prov=C.load(C.ROOT/'data/.b105/provenance.json')
        for name in ('grid.npz','rows.npz'):
            C.checkpoint(C.ROOT/'data/.b73'/name,prov['raw'][name],self.receipts)
    def unit(self,unit):
        prepared=data116.load_prepared(unit);self.prepared=prepared;self.stats=prepared['identity']['stats']
        self.manifest=prepared['identity']['manifest'];assert not set(self.manifest['train'])&set(self.manifest['val'])
        f8,mb,me=self.ctx.unit_arrays({'fit':self.manifest['train']})
        self.f8=np.full((len(self.lookup),8),np.nan);self.f8[self.R['gi']]=f8
        # Features are needed at unscored recursion rows too: use the same TRAIN-only builder on the full grid.
        wf=self.ctx.FE.window(self.manifest['train']);self.f8=wf
        self.mb,self.me,self.rb,self.re=mb,me,self.ctx.mr_b,self.ctx.mr_e
        profile=C.ROOT/'data/.b132'/unit/'profile.json'
        done=C.load(C.ROOT/'docs/paper/b132_scenario_scale.json')
        C.checkpoint(profile,done['fit_receipts'][unit]['profile.json'],self.receipts)
        self.profile=C.load(profile)
        info=C.load(C.ROOT/'data/.b105/provenance.json')['prepared'][unit]
        C.checkpoint(C.ROOT/info['path'],info['sha256'],self.receipts)
        return prepared['val']['D10']
    def models(self,unit):
        receipts=self.receipts;models={};old=C.ROOT/'data/.b105/trees'/unit
        olddone=C.load(old/'complete.json')
        for name,filename in [('GPfast','D10__F.joblib'),('shared','mixture__F.joblib')]:
            path=C.checkpoint(old/filename,olddone['files'][filename],receipts);models[name]=joblib.load(path)
        result=C.load(C.ROOT/'docs/paper/b132_scenario_scale.json')
        for name,filename in [('C','weighted700.joblib'),('D','normalized700.joblib')]:
            path=C.ROOT/'data/.b132'/unit/filename
            C.checkpoint(path,result['fit_receipts'][unit][filename],receipts);models[name]=joblib.load(path)
        folder=C.ROOT/'data/.b116/fits'/unit/'lstm/s1701';params=C.load(folder/'params.json')
        path=C.checkpoint(folder/'best.npz',params['best_sha256'],receipts)
        models['LSTM']=self.load_nn(models116.LSTM(),path)
        folder=C.ROOT/'data/.b105/confirm'/unit;done=C.load(folder/'complete.json')
        path=C.checkpoint(folder/'best.pt',done['best_sha256'],receipts)
        model=model105.AnchorTCN();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));models['TCN']=model.eval()
        if unit==C.UNITS[0]:
            for name,folder,model in [('LSTM_focused',C.ROOT/'data/.b117_focused/fits/U0_lstm_s1701',models116.LSTM()),
                ('LSTM_anchor',C.ROOT/'data/.b119/fits/U0_anchor_lstm_s1701',models119.AnchorLSTM())]:
                params=C.load(folder/'params.json');path=C.checkpoint(folder/'best.npz',params['best_sha256'],receipts)
                models[name]=self.load_nn(model,path)
        return models
    @staticmethod
    def load_nn(model,path):
        with np.load(path,allow_pickle=False) as z:
            model.load_state_dict({k.removeprefix('model.'):torch.from_numpy(z[k].copy()) for k in z.files})
        return model.eval()

def nn_row(base,buffer,real,j,times,policy,stats):
    x=base.copy();x[16:19]=0.;x[22:35]=0.
    if not buffer:return x
    last=buffer[-1];anchor=real[-1] if policy=='aware' and real else last
    x[16]=(last[1]-stats['ti_mu'])/stats['ti_sd'];x[17]=np.log1p(max(0.,times[j]-times[anchor[0]]));x[18]=1.
    # Third tuple field stores the normalized fast signal at its source row, including pseudo sources.
    x[22:35]=anchor[2]
    return x

def tree_row(ctx,gi,history,real,policy,gp,times,j):
    last=history[-1];anchor=real[-1] if policy=='aware' and real else last
    v=np.asarray([a[1] for a in history[-10:]],dtype='float64');h=last[1]
    th=[np.nan]*5 if len(v)<3 else [v.mean(),v.std(),v[-1]-v.mean(),v[-1]-v[-2],len(v)]
    row=ctx.lookup[gi];dt=ctx.R['tstep'][row] if row>=0 else (times[j]-times[j-1])/.010 if j else 0.
    age=(times[j]-times[anchor[0]])*1000.
    a=anchor[3]
    features=C.P.SF.K.anchor_scalars(np.array([gi]),np.array([a]),ctx.mb,ctx.me,ctx.rb,ctx.re)[0]
    return np.r_[dt,age,h,gp-h,abs(gp-h),th,ctx.f8[gi],features],age
