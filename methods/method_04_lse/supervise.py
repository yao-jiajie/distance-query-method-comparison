"""Bound construction subprocess RSS and elapsed time without touching other jobs."""
from pathlib import Path
import os
import json
import signal
import subprocess
import time


def process_group_rss(group):
    """Count this owned session's processes, including optional JIT compilers."""
    pages=0
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            raw=(path/'stat').read_text();fields=raw[raw.rfind(')')+2:].split()
            if int(fields[2])==group:pages+=int(fields[21])
        except (OSError,ValueError,IndexError):pass
    return pages*os.sysconf('SC_PAGE_SIZE')


def run(command,*,env,log,memory_bytes,wall_seconds):
    started=time.perf_counter();peak=0;reason=None
    with Path(log).open('w') as stream:
        p=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        status_path=Path(log).with_suffix('.process.json')
        def status():
            data={'pid':p.pid,'process_group':p.pid,'command':command,
                'running':p.poll() is None,'returncode':p.returncode,
                'wall_seconds':time.perf_counter()-started,'wall_limit_seconds':wall_seconds,
                'peak_sampled_rss_bytes':peak,'limit_bytes':memory_bytes,'stop_reason':reason}
            temporary=status_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(status_path)
        status();last_status=started
        try:
            while p.poll() is None:
                peak=max(peak,process_group_rss(p.pid))
                if peak>memory_bytes:reason='native process-group RSS limit exceeded'
                if time.perf_counter()-started>wall_seconds:reason='native operation time limit exceeded'
                if time.perf_counter()-last_status>=5:
                    status();last_status=time.perf_counter()
                if reason:
                    try:os.killpg(p.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:p.wait(timeout=3)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    raise RuntimeError(reason)
                time.sleep(.1)
            if p.returncode:raise RuntimeError(f'Native operation failed ({p.returncode}); inspect {log}')
        except BaseException:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL);p.wait()
            raise
        finally:
            status()
    return {'wall_seconds':time.perf_counter()-started,'peak_sampled_rss_bytes':peak,'limit_bytes':memory_bytes,'rss_scope':'Owned process-group RSS sum, including optional JIT compiler children; shared pages may be counted in multiple processes'}
