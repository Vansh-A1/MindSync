"""Include reviewed resources without maintaining a second source-of-truth copy."""

from pathlib import Path
from shutil import copy2
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithResources(build_py):
    def run(self):
        super().run()
        root = Path(__file__).parent
        destination = Path(self.build_lib) / "mindsync/resources"
        selected = [
            *root.glob("data/knowledge/*"),
            *root.glob("frontend/*.py"),
            *root.glob("frontend/*.css"),
            root / ".streamlit/config.toml",
            root / "evaluation/results/rag_results.json",
            root / "evaluation/agent_cases.json",
            root
            / "evaluation/phase3_live_results/public_live_qwen/agent_evaluation.json",
            *root.glob("evaluation/phase4_results/live_*/agent_evaluation.json"),
            root / "evaluation/integration/live_oss20_final/agent_evaluation.json",
        ]
        for source in selected:
            if source.is_file():
                target = destination / source.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                copy2(source, target)


setup(cmdclass={"build_py": BuildWithResources})
