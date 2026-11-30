"""Copy the shared model catalog into Python build artifacts."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self) -> None:
        super().run()
        catalog = Path(self.build_lib) / "assistvoxflow" / "models.catalog.json"
        self.copy_file("manifests/models.catalog.json", str(catalog))


setup(cmdclass={"build_py": BuildPy})
