"""Fast speech-adapter checks. These do not replace a real microphone test."""
import shutil,subprocess
from pathlib import Path
import pytest

def test_browser_voice_lifecycle_without_real_microphone():
    bundled=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node'
    node=shutil.which('node') or (str(bundled) if bundled.is_file() else None)
    if not node:pytest.skip('Optional Node runtime unavailable; browser voice requires manual verification')
    result=subprocess.run([node,str(Path(__file__).with_name('voice')/'adapter.mjs')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
