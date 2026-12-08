"""Private real-trace illustrations, with explicit GP conditioning and selection."""
def plot(out,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    for i,case in enumerate(report['selected_examples'],1):
        with np.load(out/case['array']) as z:a={k:z[k] for k in z.files}
        t=a['time']-a['time'][0];fig,axes=plt.subplots(2,1,figsize=(9,5.4),sharex=True,gridspec_kw={'height_ratios':[3,1]})
        axes[0].scatter(t,a['truth']/1000,s=6,c='#273444',alpha=.55,label='CES scoring reference',zorder=3)
        segments=np.split(np.arange(len(t)),np.flatnonzero(np.diff(t)>.03)+1)
        for key,color,width,label in [('TCN','#136FAD',1.4,'TCN: no current-shot CES'),
                ('GP10','#8B9198',.9,'GP: past CES supplied, 10 ms delay'),
                ('GP650','#CB7628',1,'GP: past CES supplied, 650 ms delay')]:
            for j,ix in enumerate(segments):axes[0].plot(t[ix],a[key][ix]/1000,c=color,lw=width,label=label if j==0 else None)
        axes[0].set_ylabel('CES-reported Ti (keV)');axes[0].legend(fontsize=8,ncol=2,loc='best')
        axes[0].set_title(f"Shot {case['shot']} | illustration selected against GP-{case['selected_delay_ms']} ms",fontsize=11)
        g=a['GP10'] if case['selected_delay_ms']==10 else a['GP650']
        delta=(a['TCN']-a['truth'])**2-(g-a['truth'])**2
        curve=np.full(len(t),np.nan)
        for k in range(len(t)):
            use=(t>=t[k]-.1)&(t<=t[k])&np.isfinite(delta)
            if use.any():curve[k]=delta[use].mean()/1e6
        axes[1].axhline(0,c='#5A6570',lw=.7)
        for ix in segments:axes[1].plot(t[ix],curve[ix],c='#7553A6',lw=1)
        axes[1].set_ylabel('TCN - GP\nSE (keV$^2$)',fontsize=9);axes[1].set_xlabel('Time since retained scored trace begins (s)')
        for ax in axes:ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
        fig.text(.01,.01,'Outcome-selected example; full eligible trace shown. Bottom: trailing 100 ms mean squared-error difference.',fontsize=8)
        fig.tight_layout(rect=(0,.035,1,1));fig.savefig(out/f'gp_case_{i}.pdf');fig.savefig(out/f'gp_case_{i}.png',dpi=170);plt.close(fig)
