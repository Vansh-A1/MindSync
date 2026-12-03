"""Run every test while preserving the frozen RAG process isolation contract."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real-rag", action="store_true", help="Use cached real models; no downloads"
    )
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    rag = sorted((root / "tests/ai").glob("test_rag*.py")) + [
        root / "tests/ai" / name
        for name in (
            "test_reranker.py",
            "test_weighted_fusion.py",
            "test_retrieval_regression.py",
        )
    ]
    other = sorted(set((root / "tests").rglob("test_*.py")) - set(rag))
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        MINDSYNC_RAG_REAL_TESTS="1" if args.real_rag else "0",
        MINDSYNC_AGENT_REAL_RAG="1" if args.real_rag else "0",
        MINDSYNC_AGENT_LIVE_TEST="0",
        LANGSMITH_TRACING="false",
    )
    # Fast and cached-model tests never use credentials inherited from a shell.
    for key in ("LLM_API_KEY", "FALLBACK_LLM_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "LANGSMITH_API_KEY"):
        env.pop(key, None)
    env["LLM_FAILOVER_ENABLED"] = "false"
    results = []
    for name, paths in (("rag", rag), ("application", other)):
        command = [sys.executable, "-m", "pytest", "-q", *map(str, paths)]
        if args.report_dir:
            args.report_dir.mkdir(parents=True, exist_ok=True)
            report = args.report_dir / f"{name}.xml"
            if report.exists():
                parser.error(
                    f"Preserve previous results; choose a new report directory: {report}"
                )
            command.append(f"--junitxml={report.resolve()}")
        print(
            f"Running {name}: {len(paths)} test modules in an isolated process",
            flush=True,
        )
        results.append(subprocess.run(command, cwd=root, env=env).returncode)
    return int(any(results))


if __name__ == "__main__":
    raise SystemExit(main())
