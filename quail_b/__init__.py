"""QUAIL-B document tables, query definitions, and reference labels."""

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from quail_b.benchmark import load_benchmark, select_queries
from quail_b.data import load_table
from quail_b.labels import load_ground_truth, load_ground_truth_workload
from quail_b.queries import QuerySpec, get_query
from quail_b.reporting import report
from quail_b.run import run
from quail_b.scoring import RunOutput

try:
    __version__ = version("quail-b")
except PackageNotFoundError:
    __version__ = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )["project"]["version"]

__all__ = [
    "QuerySpec",
    "RunOutput",
    "get_query",
    "load_benchmark",
    "load_ground_truth",
    "load_ground_truth_workload",
    "load_table",
    "report",
    "run",
    "select_queries",
]
