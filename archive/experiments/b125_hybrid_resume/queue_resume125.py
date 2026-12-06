"""Resume the frozen queue, preserving completed fits and original limits."""
import time,traceback
import common_resume125 as R
C=R.C
import queue125 as Q


def main():
    resume_launched=time.time()
    pre=R.preflight(archive=True);R.W.mkdir(parents=True,exist_ok=True)
    original=C.read(C.OUT/'workflow/resume1/resume_clock.json');stop=C.read(C.OUT/'workflow/resume1/author_stop_resume1.json')
    paused=resume_launched-stop['stopped'];assert paused>=0
    effective=original['effective_original_started']
    C.save(R.W/'resume_clock.json',{'original_started':original['effective_original_started'],'excluded_author_pause_seconds':0,
        'observed_stop_to_launch_seconds':paused,'clock_policy':'Conservatively charge second pause, runtime qualification and recovery against inherited overall boundary.',
        'effective_original_started':effective,'GPU_end':effective+60*3600,'CPU_end':effective+72*3600,'resume_sources':pre['resume_sources']})
    Q.W=R.W
    old_status=Q.status
    def status(state,**extra):
        old_status(state,**extra);C.save(C.OUT/'workflow/status.json',C.read(R.W/'status.json'))
    Q.status=status
    old_idle=Q.idle
    Q.idle=lambda deadline:old_idle(min(time.time()+2*3600,effective+60*3600))
    old_stage=Q.stage
    def stage(label,script,args,deadline):
        if label=='qualification':
            assert C.sha(C.OUT/'qualification.json')==pre['qualification_sha256'];return
        for rel,expected in pre['completed_fits'].items():
            if label==rel.removeprefix('fits/').replace('/','_'):
                assert R.hashes(C.OUT/rel)==expected;return
        R.guard()
        if label==R.UNIT+'_'+R.KIND:script=str(R.HERE/'resume_train125.py')
        elif '--kind' in args and args[args.index('--kind')+1].startswith('observer_'):script=str(R.HERE/'fresh_hybrid125.py')
        elif label=='audit':script=str(R.HERE/'audit_resume125.py')
        old_stage(label,script,args,deadline)
    Q.stage=stage
    source=(C.HERE/'queue125.py').read_text(encoding='utf8')
    anchor='sources=C.sources();now=time.time()';assert source.count(anchor)==1
    source=source.replace(anchor,'sources=C.sources();now=effective_origin')
    ns=dict(vars(Q));ns['__name__']='continued_queue125';ns['effective_origin']=effective
    exec(compile(source,str(C.HERE/'queue125.py'),'exec'),ns)
    # exec defines stage/status again; retain the guarded operational wrappers.
    ns.update(stage=stage,status=status,idle=Q.idle,W=R.W)
    ns['main']()
    C.save(C.OUT/'workflow/closeout.json',{**C.read(R.W/'closeout.json'),'resume':'hybrid_resume1'})


if __name__=='__main__':
    try:main()
    except BaseException as e:
        R.W.mkdir(parents=True,exist_ok=True)
        C.save(R.W/'failure.json',{'state':'failed','error':repr(e),'traceback':traceback.format_exc(),'no_retry':True})
        C.save(C.OUT/'workflow/status.json',C.read(R.W/'failure.json'))
        try:Q.notify('B125 재개가 멈췄습니다. 체크포인트와 로그는 보존했습니다. '+str(e))
        except Exception:pass
        raise
