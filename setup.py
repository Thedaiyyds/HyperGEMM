"""Setuptools + CMake build wrapper for HyperGEMM."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str, source_dir: str = ".") -> None:
        super().__init__(name, sources=[])
        self.source_dir = os.fspath(Path(source_dir).resolve())


class CMakeBuild(build_ext):
    def build_extension(self, ext: CMakeExtension) -> None:
        ext_fullpath = Path.cwd() / self.get_ext_fullpath(ext.name)
        extdir = ext_fullpath.parent.resolve()
        extdir.mkdir(parents=True, exist_ok=True)

        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DHYPERGEMM_EXT_OUTPUT_DIR={extdir}",
            "-DHYPERGEMM_BUILD_PYTHON=ON",
            f"-DHYPERGEMM_BUILD_TESTS={os.environ.get('HYPERGEMM_BUILD_TESTS', 'OFF')}",
            f"-DHYPERGEMM_ENABLE_ALL_SCHEDULERS={os.environ.get('HYPERGEMM_ENABLE_ALL_SCHEDULERS', 'OFF')}",
            f"-DHYPERGEMM_CUDA_ARCHS={os.environ.get('HYPERGEMM_CUDA_ARCHS', '120f')}",
            f"-DCMAKE_BUILD_TYPE={os.environ.get('CMAKE_BUILD_TYPE', 'Release')}",
        ]
        cutlass_dir = os.environ.get("HYPERGEMM_CUTLASS_DIR")
        if cutlass_dir:
            cmake_args.append(f"-DHYPERGEMM_CUTLASS_DIR={cutlass_dir}")
        if shutil.which("ninja"):
            cmake_args += ["-G", "Ninja"]

        env = os.environ.copy()
        subprocess.run(["cmake", ext.source_dir, *cmake_args], cwd=build_temp, env=env, check=True)
        build_cmd = ["cmake", "--build", "."]
        jobs = os.environ.get("MAX_JOBS")
        if jobs:
            build_cmd += ["-j", jobs]
        subprocess.run(build_cmd, cwd=build_temp, env=env, check=True)


setup(
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    ext_modules=[CMakeExtension("hypergemm._C")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
