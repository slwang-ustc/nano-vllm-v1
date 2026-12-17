"""Run one serving workload or a reproducible experiment matrix."""
from benchmarks.cli import main, parse_args
from benchmarks.gpu_monitor import monitor_gpus, subprocess
from benchmarks.metrics import LATENCIES, PERCENTILES, print_report, summarize, write_report
from benchmarks.runner import SimulationClock, benchmark, measure, run_workload
from benchmarks.workload import make_prompts

# Existing scripts may import the original single-run helpers from this entry point.
__all__ = ["LATENCIES", "PERCENTILES", "SimulationClock", "benchmark", "main", "make_prompts",
           "measure", "monitor_gpus", "parse_args", "print_report", "run_workload", "subprocess",
           "summarize", "write_report"]


if __name__ == "__main__":
    main()
