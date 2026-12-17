"""Optional device samples for real benchmarks only."""
from contextlib import contextmanager
import subprocess
import sys
from threading import Event, Thread


@contextmanager
def monitor_gpus(interval):
    samples = []
    if not interval:
        yield samples
        return
    stop = Event()

    def poll():
        fields = "timestamp,index,utilization.gpu,memory.used,memory.total"
        while not stop.is_set():
            try:
                result = subprocess.check_output(
                    ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                    text=True, timeout=5,
                )
                for line in result.splitlines():
                    stamp, index, util, used, total = map(str.strip, line.split(","))
                    samples.append(dict(timestamp=stamp, index=int(index), utilization_pct=float(util),
                                        memory_used_mib=float(used), memory_total_mib=float(total)))
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                print(f"GPU monitoring stopped ({exc})", file=sys.stderr)
                return
            stop.wait(interval)

    thread = Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()
