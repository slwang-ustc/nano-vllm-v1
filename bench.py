"""Offline LLM.generate benchmark with variable-length requests."""
from benchmarks.cli import main as run_benchmark


def main(argv=None):
    run_benchmark(argv, offline=True)


if __name__ == "__main__":
    main()
