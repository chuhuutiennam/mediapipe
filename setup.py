"""Bundle the worker's proto snapshot in the installed package."""
from pathlib import Path
from shutil import copyfile

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        if self.editable_mode or self.dry_run:
            return
        source = Path(__file__).parent / "src" / "proto" / "video.proto"
        target = Path(self.build_lib) / "mediapipe_video" / "video.proto"
        copyfile(source, target)


setup(cmdclass={"build_py": BuildPy})
