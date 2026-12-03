import hashlib
import os
from pathlib import Path
import subprocess
import socket
import sys

import pytest

from mindsync.cli import materialize, validate_ports, SetupError


def test_launcher_refuses_occupied_or_duplicate_ports():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        with pytest.raises(SetupError, match="unavailable"):
            validate_ports(port)
    with pytest.raises(SetupError, match="different"):
        validate_ports(8000, 8000)
    with pytest.raises(SetupError, match="between"):
        validate_ports(0)


def test_setup_materializes_exact_resources_idempotently(tmp_path):
    assert materialize(tmp_path) >= 8
    root = Path(__file__).parents[2]
    for name in (
        "sources.json",
        "passages.jsonl",
        "verified_sections.jsonl",
        "verification.json",
    ):
        expected = root / "data/knowledge" / name
        actual = tmp_path / "data/knowledge" / name
        assert (
            hashlib.sha256(actual.read_bytes()).digest()
            == hashlib.sha256(expected.read_bytes()).digest()
        )
    timestamp = (tmp_path / "frontend/app.py").stat().st_mtime_ns
    materialize(tmp_path)
    assert (tmp_path / "frontend/app.py").stat().st_mtime_ns == timestamp


def test_launcher_allows_immediate_restart_after_serving_connection():
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen(1)
        with pytest.raises(SetupError, match="unavailable"):
            validate_ports(port)
        with socket.create_connection(("127.0.0.1", port)) as client:
            connection, _ = listener.accept()
            connection.close()  # Server initiates close; leaves TIME_WAIT.
            assert client.recv(1) == b""
    validate_ports(port)


def test_setup_preserves_conflicting_resources(tmp_path):
    materialize(tmp_path)
    edited = tmp_path / "data/knowledge/sources.json"
    edited.write_text("local uncommitted work")
    with pytest.raises(RuntimeError, match="Existing resource differs"):
        materialize(tmp_path)
    assert edited.read_text() == "local uncommitted work"


def test_home_paths_independent_of_working_directory(tmp_path):
    root = Path(__file__).parents[2]
    env = {
        **os.environ,
        "MINDSYNC_HOME": str(tmp_path / "home"),
        "PYTHONPATH": str(root / "src"),
    }
    code = "from mindsync.paths import PROJECT_ROOT, KNOWLEDGE_DIR; from mindsync.config import Settings; print(PROJECT_ROOT); print(KNOWLEDGE_DIR); print(Settings.from_env().db_path)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        str(tmp_path / "home"),
        str(tmp_path / "home/data/knowledge"),
        str(tmp_path / "home/runtime/mindsync.db"),
    ]
    assert not (tmp_path / "home").exists()  # Import does not write or download.
