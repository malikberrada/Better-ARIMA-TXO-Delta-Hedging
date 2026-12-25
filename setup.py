"""Build the native C ABI from source on every wheel build. No CMake."""

import hashlib
import os
import struct
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

WINDOWS = sys.platform == "win32"
# Optional cross check on a POSIX build host with ziglang installed.
CROSS = not WINDOWS and os.environ.get("BETTER_ARIMA_CROSS") == "win_amd64"
WIN_TARGET = WINDOWS or CROSS


class NativePackage(Distribution):
    def has_ext_modules(self):
        # Platform-specific installation path, without a CPython ABI dependency.
        return True


class Build(build_py):
    def run(self):
        super().run()
        src = Path("src/better_arima/kernels.cu").resolve()
        outdir = (Path(self.build_lib) / "better_arima").resolve()
        outdir.mkdir(exist_ok=True, parents=True)
        if (
            WINDOWS
            and sysconfig.get_platform().lower().replace("-", "_") != "win_amd64"
        ):
            raise RuntimeError("Install 64-bit x86 Python for the Windows build.")
        filename = "_engine.dll" if WIN_TARGET else "_engine.so"
        print(
            "[native] C++17 source",
            src,
            "sha256",
            hashlib.sha256(src.read_bytes()).hexdigest(),
            flush=True,
        )
        with TemporaryDirectory(prefix="ba-cpp-") as tmp:
            output = Path(tmp) / filename
            if WIN_TARGET:
                import ziglang

                compiler = Path(ziglang.__file__).resolve().parent / (
                    "zig.exe" if WINDOWS else "zig"
                )
                cmd = [
                    str(compiler),
                    "c++",
                    "-target",
                    "x86_64-windows-gnu",
                    "-fno-exceptions",
                    "-fno-rtti",
                    "-s",
                    "-shared",
                ]
            else:
                cmd = [
                    os.environ.get("CXX", "c++"),
                    "-fPIC",
                    "-dynamiclib" if sys.platform == "darwin" else "-shared",
                ]
            cmd += [
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-x",
                "c++",
                str(src),
                "-o",
                str(output),
            ]
            print("[native] compiler", cmd[0], flush=True)
            subprocess.run(cmd, cwd=tmp, check=True)
            binary = output.read_bytes()
            if WIN_TARGET:
                offset = struct.unpack_from("<I", binary, 60)[0]
                if (
                    binary[:2] != b"MZ"
                    or binary[offset : offset + 6] != b"PE\0\0\x64\x86"
                ):
                    raise RuntimeError("Expected a 64-bit Windows PE library")
            (outdir / filename).write_bytes(binary)
            print(
                "[native] built",
                filename,
                "sha256",
                hashlib.sha256(binary).hexdigest(),
                flush=True,
            )


class Wheel(bdist_wheel):
    def get_tag(self):
        plat = "win_amd64" if WIN_TARGET else super().get_tag()[2]
        return "py3", "none", plat


setup(distclass=NativePackage, cmdclass={"build_py": Build, "bdist_wheel": Wheel})
