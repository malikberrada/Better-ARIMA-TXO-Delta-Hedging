"""Regression for NVRTC 12.9 Windows: the .alt.dll may sort before the primary."""

import tempfile
from importlib.metadata import PathDistribution
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import better_arima.backend as be


class NVRTCPair(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Windows TEMP may contain a short 8.3 alias. Compare canonical paths,
        # while retaining the original temporary path for metadata discovery.
        temp_root = Path(tmp.name) / "Windows paths & spaces"
        self.root = temp_root.parent.resolve(strict=True) / temp_root.name
        self.folder = self.root / "nvidia/cuda_nvrtc/bin"
        self.folder.mkdir(parents=True)
        self.alt = self.folder / "nvrtc64_120_0.alt.dll"
        self.primary = self.folder / "nvrtc64_120_0.dll"
        self.support = self.folder / "nvrtc-builtins64_129.dll"
        files = [self.support, self.alt, self.primary]
        for f in files:
            f.touch()
        metadata = self.root / "nvidia_cuda_nvrtc_cu12-12.9.86.dist-info"
        metadata.mkdir()
        (metadata / "RECORD").write_text(
            "".join(f.relative_to(self.root).as_posix() + ",,0\n" for f in files)
        )
        self.dist = PathDistribution(temp_root / metadata.name)

    def test_windows_record_order(self):
        self.assertEqual(self.dist.files[1].name, self.alt.name)
        self.assertEqual(
            be._windows_nvrtc_pair(be._windows_nvrtc_bin(self.dist)),
            (self.primary, self.support),
        )

    def test_do_not_select_alternate(self):
        self.primary.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "nvrtc64_120_0.dll"):
            be._windows_nvrtc_pair(self.folder)

    def test_missing_matching_builtins(self):
        self.support.unlink()
        (self.folder / "nvrtc-builtins64_126.dll").touch()
        with self.assertRaisesRegex(FileNotFoundError, "nvrtc-builtins64_129.dll"):
            be._windows_nvrtc_pair(self.folder)

    def test_absolute_paths_and_cleanup(self):
        calls = []
        manager = Mock()
        from contextlib import contextmanager

        @contextmanager
        def directory(path):
            calls.append(("open", path))
            try:
                yield
            finally:
                calls.append(("close", path))

        manager.name = "nt"
        manager.add_dll_directory = directory

        def mockdll(path):
            calls.append(("load", path))
            return str(path)

        with (
            patch.object(be, "os", manager),
            patch.object(be, "distribution", return_value=self.dist),
            patch.object(be.ct, "CDLL", side_effect=mockdll),
        ):
            with self.assertRaisesRegex(RuntimeError, "test cleanup"):
                with be._nvrtc() as target:
                    self.assertEqual(target, str(self.primary))
                    raise RuntimeError("test cleanup")
        self.assertEqual(
            calls,
            [
                ("open", str(self.folder)),
                ("load", str(self.support)),
                ("load", str(self.primary)),
                ("close", str(self.folder)),
            ],
        )
