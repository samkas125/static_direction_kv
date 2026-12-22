"""LongBench generation benchmark on compressed key caches. See README.md in this folder."""

from pathlib import Path

from static_direction_kv.benchmarks import main

if __name__ == "__main__":
    main("longbench", Path(__file__).resolve().parent)
