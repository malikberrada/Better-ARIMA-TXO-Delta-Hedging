"""Build, install, and check Better-ARIMA from the current source tree."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cuda", action="store_true", help="Install NVRTC and compile PTX for sm_86."
    )
    ap.add_argument(
        "--verify-gpu",
        action="store_true",
        help="Also run CPU vs GPU parity tests. Implies --cuda.",
    )
    ap.add_argument(
        "--venv",
        type=Path,
        default=ROOT / ".venv",
        help="Virtual environment to create or reuse. Relative to the working directory.",
    )
    ap.add_argument(
        "--locked",
        action="store_true",
        help="Install SHA-256 pinned dependencies for 64-bit CPython 3.12.",
    )
    args = ap.parse_args()
    ENV = args.venv.resolve()
    PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    cuda = args.cuda or args.verify_gpu
    total = 5 + int(cuda) + int(args.verify_gpu)
    started = time.monotonic()

    def stage(i, label):
        print(
            f"\n[{i}/{total}] {label}  ({time.monotonic() - started:.1f}s)", flush=True
        )

    def run(cmd, cwd=ROOT):
        with subprocess.Popen([str(s) for s in cmd], cwd=cwd) as task:
            try:
                while True:
                    try:
                        result = task.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        print(
                            f"  En cours... {time.monotonic() - started:.0f}s",
                            flush=True,
                        )
            except KeyboardInterrupt:
                if task.poll() is None:
                    task.terminate()
                raise
            if result:
                raise SystemExit(f"Erreur {result} pendant la commande ci-dessus.")

    if sys.version_info < (3, 10) or struct.calcsize("P") != 8:
        raise SystemExit(
            f"{sys.executable} is not Python 3.10+ x64. Try py -3.12 build_install.py on Windows."
        )
    if args.locked and (
        sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython"
    ):
        raise SystemExit(
            "The locked build needs CPython 3.12 x64. Use py -3.12 on Windows."
        )
    stage(1, "Environnement Python local")
    if not PY.is_file():
        run([sys.executable, "-m", "venv", ENV])
    if not (ENV / "pyvenv.cfg").is_file():
        raise SystemExit(
            "Le dossier .venv ne correspond pas a un environnement virtuel."
        )
    py = [PY, "-I", "-m"]
    pip = [*py, "pip", "--disable-pip-version-check"]
    run([*py, "pip", "--version"])

    build_flags = []
    if args.locked:
        run(
            [
                PY,
                "-I",
                "-c",
                (
                    "import struct, sys, sysconfig; "
                    "ok = (sys.version_info[:2] == (3, 12) and sys.implementation.name == 'cpython' "
                    "and struct.calcsize('P') == 8 and sysconfig.get_platform() in "
                    "('linux-x86_64', 'win-amd64')); "
                    "sys.exit(0 if ok else 'Use a fresh CPython 3.12 x64 venv on Windows or Linux.')"
                ),
            ]
        )
        lock = ROOT / "requirements"
        print("Installing pinned build and runtime wheels from", lock, flush=True)
        run(
            [
                *pip,
                "install",
                "--require-hashes",
                "--only-binary=:all:",
                "--force-reinstall",
                "-r",
                lock / "build.txt",
                "-r",
                lock / ("cuda.txt" if cuda else "cpu.txt"),
            ]
        )
        build_flags.append("--no-build-isolation")

    stage(2, "Compilation C++17 depuis kernels.cu et generation de la wheel")
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ba-build-") as name:
        work = Path(name)
        # A clean source copy prevents an earlier build from supplying native files.
        for filename in (
            "setup.py",
            "pyproject.toml",
            "README.md",
            "README.fr.md",
            "CITATION.cff",
            "reproduce.py",
            "MANIFEST.in",
            "requirements-reference.txt",
            "robustness.py",
            "audit_hedge.py",
            "audit_pricing.py",
            "replay_hedge.py",
            "build_install.py",
            "DATA_NOTICE.md",
        ):
            shutil.copyfile(ROOT / filename, work / filename)
        for folder in (
            "src/better_arima",
            "tests",
            "docs",
            "reference",
            "requirements",
            "scripts",
        ):
            shutil.copytree(
                ROOT / folder,
                work / folder,
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    "*.dll",
                    "*.pyd",
                    "*.so",
                    "*.pyc",
                    "*.obj",
                    "*.pdb",
                    "*.lib",
                    "*.whl",
                ),
            )
        run(
            [
                *pip,
                "wheel",
                *build_flags,
                "--no-deps",
                "-v",
                "--wheel-dir",
                work / "wheels",
                ".",
            ],
            cwd=work,
        )
        wheels = list((work / "wheels").glob("better_arima-*.whl"))
        if len(wheels) != 1:
            raise SystemExit("La compilation doit produire exactement une wheel.")
        built = wheels[0]
        stage(3, "Verification de la wheel")
        lib = "_engine.dll" if os.name == "nt" else "_engine.so"
        with zipfile.ZipFile(built) as z:
            if z.testzip() is not None:
                raise SystemExit("Archive corrompue.")
            raw = z.read("better_arima/" + lib)
            if (
                z.read("better_arima/kernels.cu")
                != (ROOT / "src/better_arima/kernels.cu").read_bytes()
            ):
                raise SystemExit("Source CUDA differente.")
            if not raw or not all(
                z.getinfo(f"better_arima/data/{part}txo.csv.gz").file_size
                for part in ("", "historical/", "december/")
            ):
                raise SystemExit("Moteur ou donnees absents.")
        target = DIST / built.name
        shutil.copy2(built, target)
        print("Wheel :", target, flush=True)
        print("SHA-256 :", hashlib.sha256(target.read_bytes()).hexdigest(), flush=True)

    stage(4, "Installation de la wheel locale et de ses dependances")
    if not args.locked:
        run([*pip, "install", str(target) + ("[cuda]" if cuda else "")])
    # Never reuse a previous local build just because its version matches.
    run([*pip, "install", "--force-reinstall", "--no-deps", target])
    run([*pip, "check"])
    stage(5, "Verification du binaire installe et tests CPU")
    digest = hashlib.sha256(raw).hexdigest()
    check = (
        "from pathlib import Path; import better_arima,hashlib,sys; "
        "f=Path(better_arima.__file__).with_name(sys.argv[1]); "
        "print('Moteur charge', f); "
        "sys.exit(0 if hashlib.sha256(f.read_bytes()).hexdigest()==sys.argv[2] else 1)"
    )
    run([PY, "-I", "-c", check, lib, digest])
    run([*py, "better_arima", "verify", "--device", "cpu"])
    if cuda:
        stage(6, "Compilation CUDA NVRTC vers PTX sm_86")
        run([*py, "better_arima", "ptx", "--arch", "86"])
    if args.verify_gpu:
        stage(7, "Comparaison des six operations CPU et CUDA")
        run([*py, "better_arima", "verify", "--device", "cuda"])
    print("\nInstallation terminee. Python :", PY, flush=True)
    print("Wheel :", target, flush=True)


if __name__ == "__main__":
    main()
