"""Bounded retry of filesystem publication, never repetition of scientific computation."""
import json,os,time
from pathlib import Path
METADATA={'status.json','progress.json','heartbeat.json','child.json'}
def store(path,value,writer,attempts=20,pause=.05):
    path=Path(path)
    for attempt in range(attempts):
        try:
            writer(path,value);return True
        except PermissionError:
            if attempt+1<attempts:time.sleep(pause)
            else:
                if path.name not in METADATA:raise
                # A display update must not terminate valid fits or become a scientific success marker.
                journal=path.with_name(path.name+'.journal.'+str(os.getpid())+'.jsonl')
                with journal.open('a',encoding='utf8') as stream:
                    stream.write(json.dumps({'updated':time.time(),'canonical_write_failed':True,'value':value},allow_nan=False)+'\n')
                return False
