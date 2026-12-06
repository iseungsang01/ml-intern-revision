"""Read-only one-shot cvmux notification after B122 audit/publication or failure."""
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import psutil

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/.b122'
STATE=OUT/'notification_complete'
APP=Path(os.environ['LOCALAPPDATA'])/'Programs/cvmux'
FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)


def read(path):return json.loads(path.read_text(encoding='utf8'))


def save(name,value):
    p=STATE/name;tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=True,indent=2),encoding='utf8');tmp.replace(p)


def detect():
    status=read(OUT/'workflow/status.json')
    close=OUT/'workflow/closeout.json'
    if close.exists():
        done=read(close);audit=read(OUT/'audit.json')
        assert done['all_pass'] and audit['all_pass']
        assert (ROOT/'docs/paper/b122_pinn.md').exists()
        return {'kind':'complete','message':'PINN 비교 실험 완료: 24개 학습, 독립 검산, 결과 저장과 커밋·푸시까지 끝났습니다. docs/paper/b122_pinn.md에서 결과를 확인할 수 있습니다.'}
    if status['state'] in ('failed','paused_by_author','stopped_by_author','paused'):
        return {'kind':status['state'],'message':'PINN 비교 실험이 중단됐습니다. 단계: '+str(status.get('phase','unknown'))+'. 상태: '+status['state']+'. 기록과 체크포인트는 보존되어 있습니다.'}
    start=read(OUT/'workflow/started.json')
    if time.time()-status.get('updated',0)>90:
        try:
            process=psutil.Process(start['pid'])
            alive=any('b122_neural_pinn' in a and 'queue122.py' in a for a in process.cmdline())
        except (psutil.NoSuchProcess,psutil.AccessDenied):alive=False
        if not alive:return {'kind':'process_exited','message':'PINN 실행 프로세스가 종료됐으나 최종 완료 확인은 없습니다. 종료 기록을 확인해 주세요.'}
    if time.time()>start['CPU_end']+120:
        return {'kind':'watch_boundary','message':'PINN 등록 실행 기한이 지났습니다. 최종 완료 상태를 확인해 주세요.'}
    return None


def notify(message):
    assert os.environ.get('CVMUX')=='1' and os.environ.get('CVMUX_SESSION_ID')
    env={**os.environ,'ELECTRON_RUN_AS_NODE':'1'}
    done=subprocess.run([str(APP/'cvmux.exe'),str(APP/'resources/cli/cvmux.mjs'),
        '--json','notify',message,'--title','PINN 실험 완료 알림','--session',os.environ['CVMUX_SESSION_ID']],
        env=env,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=FLAGS)
    assert done.returncode==0,'Notification delivery failed: '+done.stderr[:300]
    return done.stdout.strip()


def main():
    STATE.mkdir(parents=True,exist_ok=True)
    assert os.environ.get('CVMUX')=='1' and os.environ.get('CVMUX_SESSION_ID')
    assert (APP/'cvmux.exe').is_file() and (APP/'resources/cli/cvmux.mjs').is_file()
    with (STATE/'started.json').open('x',encoding='utf8') as f:
        json.dump({'pid':os.getpid(),'started':time.time(),'notify_on':'audit/publication complete or failure'},f)
    save('ready.json',{'ready':True,'pid':os.getpid(),'updated':time.time(),'initial_notification_sent':False})
    while True:
        event=detect()
        if event:
            save('detected.json',{**event,'detected':time.time()})
            for attempt in range(5):
                try:
                    response=notify(event['message'])
                    save('delivered.json',{**event,'delivered':time.time(),'response':response})
                    return
                except Exception as e:
                    save('delivery_error.json',{'attempt':attempt+1,'error':str(e),'updated':time.time()})
                    time.sleep(15)
            raise RuntimeError('Bounded notification retries exhausted')
        save('heartbeat.json',{'pid':os.getpid(),'updated':time.time(),'state':'watching'})
        time.sleep(15)


if __name__=='__main__':
    try:main()
    except BaseException:
        STATE.mkdir(parents=True,exist_ok=True)
        save('failed.json',{'error':traceback.format_exc(),'updated':time.time()})
        raise
