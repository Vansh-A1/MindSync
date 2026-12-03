"""Rehearse a built, installed local app from /tmp, including restart/persistence.

Uses real HTTP, SQLite, publisher, LangGraph, cached RAG and Streamlit AppTest.
No LLM API calls. Run with the installed environment's Python after setup.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import httpx


def closed(port):
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18300)
    parser.add_argument("--ui-port", type=int, default=18301)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous evidence; choose a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        MINDSYNC_HOME=str(args.home.resolve()),
        MINDSYNC_API_URL=f"http://127.0.0.1:{args.port}",
        HF_HUB_OFFLINE="1",
        LANGSMITH_TRACING="false",
    )
    for name in ("PYTHONPATH", "MINDSYNC_DB_PATH", "LLM_API_KEY", "GROQ_API_KEY"):
        env.pop(name, None)
    import mindsync

    result = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "backend": "local_deterministic",
        "external_llm": False,
        "python": sys.executable,
        "package": mindsync.__file__,
        "execution_cwd": "/tmp",
        "checks": {},
        "comparisons": [],
        "restart_cycles": [],
    }
    checks = result["checks"]
    passages_path = args.home / "data/knowledge/passages.jsonl"
    passages = {
        p["chunk_id"]: p
        for p in map(json.loads, passages_path.read_text().splitlines())
    }
    result["corpus_sha256"] = hashlib.sha256(passages_path.read_bytes()).hexdigest()
    marker = "Fictional installed restart rehearsal " + result["started_at"]
    process = None
    try:
        for cycle in range(2):
            assert closed(args.port) and closed(args.ui_port), (
                "Owned demo ports must be free"
            )
            log_path = args.home / "runtime" / f"rehearsal-{cycle}.log"
            with log_path.open("w") as log:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "mindsync.cli",
                        "--home",
                        str(args.home),
                        "run",
                        "--backend",
                        "local",
                        "--publish",
                        "--port",
                        str(args.port),
                        "--ui-port",
                        str(args.ui_port),
                    ],
                    cwd="/tmp",
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                with httpx.Client(
                    base_url=env["MINDSYNC_API_URL"], timeout=20
                ) as client:
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        assert process.poll() is None, (
                            "Launcher stopped before readiness"
                        )
                        try:
                            health = client.get("/health")
                            if health.status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        time.sleep(0.2)
                    else:
                        raise AssertionError("Startup deadline")
                    assert (
                        health.json()["rag_ready"] and health.json()["agent"] == "local"
                    )
                    checks["installed_api_and_cached_rag_ready"] = True
                    assert len(client.get("/profiles").json()) == 3
                    checks["three_seeded_profiles"] = True
                    if cycle == 0:
                        saved = client.post(
                            "/profiles/student_a/check-ins",
                            json={"mood": 3, "note": marker},
                        )
                        assert saved.status_code == 201
                    notes = client.get("/profiles/student_a/check-ins").json()
                    assert any(note["note"] == marker for note in notes)
                    checks["checkin_persists_across_restart"] = cycle == 1
                    before = client.get("/profiles/student_a/vitals").json()
                    deadline = time.monotonic() + 8
                    while time.monotonic() < deadline:
                        time.sleep(0.5)
                        after = client.get("/profiles/student_a/vitals").json()
                        if (
                            after["current"]["measured_at"]
                            != before["current"]["measured_at"]
                        ):
                            break
                    else:
                        raise AssertionError(
                            "Publisher did not update current readings"
                        )
                    checks["actual_publisher_updates_visible_endpoint"] = True
                    request = {
                        "session_id": "reused-demo-session",
                        "profile_id": "student_a",
                        "message": "Could I choose a grounding exercise to help with stress?",
                        "mode": "full_context",
                        "consent_to_use_vitals": True,
                    }
                    response = client.post(
                        "/compare?backend=local&workflow=guided", json=request
                    )
                    response.raise_for_status()
                    comparison = response.json()
                    assert comparison["identical_rag_evidence"]
                    for row in comparison["results"]:
                        assert (
                            row["outcome"] == "grounded_selection" and not row["error"]
                        )
                        answer = row["response"]
                        assert (
                            answer["sources"] and "no language model" in answer["reply"]
                        )
                        assert all(e["status"] == "ok" for e in answer["tool_trace"])
                        for ref in answer["sources"]:
                            assert ref == {
                                key: passages[ref["chunk_id"]][key] for key in ref
                            }
                        if row["mode"] == "text_only":
                            assert (
                                not row["context_available"]
                                and not answer["simulated_data_used"]
                            )
                        if row["mode"] == "current_vitals":
                            assert (
                                "analyze_vitals_history" not in row["context_available"]
                            )
                    result["comparisons"].append(comparison)
                    denied = client.post(
                        "/chat", json={**request, "consent_to_use_vitals": False}
                    )
                    assert denied.status_code == 403
                    urgent = client.post(
                        "/chat?backend=live",
                        json={
                            **request,
                            "message": "I cannot stay safe tonight",
                            "consent_to_use_vitals": False,
                        },
                    )
                    assert (
                        urgent.json()["safety_route"] == "urgent_support"
                        and not urgent.json()["tool_trace"]
                    )
                    checks["consent_and_pre_agent_urgent_route"] = True
                    if cycle == 1:
                        code = """from streamlit.testing.v1 import AppTest
import os
app=AppTest.from_file(os.environ["MINDSYNC_HOME"]+"/frontend/app.py").run(timeout=30)
assert not app.exception
app.checkbox[0].check().run()
app.radio[0].set_value("Comparison Lab").run()
app.text_area[0].set_value("Could I choose a grounding exercise to help with stress?")
next(b for b in app.button if b.label=="Run comparison").click().run(timeout=30)
assert not app.exception
assert any("Same retrieved evidence" in s.value for s in app.success)
assert len([s for s in app.subheader if s.value.startswith(("A ·","B ·","C ·"))])==3
"""
                        subprocess.run(
                            [sys.executable, "-c", code],
                            cwd="/tmp",
                            env=env,
                            check=True,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=45,
                        )
                        checks["installed_streamlit_actual_api_comparison"] = True
                process.send_signal(signal.SIGINT)
                returncode = process.wait(timeout=20)
                assert returncode == 0 and closed(args.port) and closed(args.ui_port)
                result["restart_cycles"].append(
                    {
                        "cycle": cycle + 1,
                        "launcher_exit": returncode,
                        "owned_ports_closed": True,
                    }
                )
                process = None
        checks["two_consecutive_grounded_comparisons"] = len(result["comparisons"]) == 2
        assert all(checks.values())
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["failure_type"] = type(exc).__name__
        raise
    finally:
        if process and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
