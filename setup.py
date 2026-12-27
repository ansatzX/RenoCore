"""Build a ctypes library with a platform-specific wheel tag."""

import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError


try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel


class PlatformWheel(bdist_wheel):
    """Platform wheel independent of the CPython ABI."""

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


class Build(build_ext):
    def get_ext_filename(self, fullname):
        return os.path.join(*fullname.split(".")) + ".so"

    def supports(self, flag):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "probe.c"
            src.write_text("int probe(void) { return 0; }\n")
            try:
                self.compiler.compile(
                    [str(src)], output_dir=tmp, extra_postargs=["-Werror", flag]
                )
            except CompileError:
                return False
        return True

    def build_extensions(self):
        if platform.system() != "Linux":
            raise RuntimeError("RenoCore requires Linux pthread affinity")
        # Setuptools ignores flag changes when checking timestamps.
        self.force = self.compiler.force = True
        if (
            os.environ.get("RENOCORE_NATIVE") == "1"
            and os.environ.get("RENOCORE_PORTABLE") != "1"
        ):
            flags = ["-march=native"]
            x86 = platform.machine().lower() in {"x86_64", "amd64"}
            if x86 and os.environ.get("RENOCORE_AVX512") == "1":
                flags.append("-mprefer-vector-width=512")
            for flag in flags:
                if self.supports(flag):
                    self.extensions[0].extra_compile_args.append(flag)
        super().build_extensions()


setup(
    cmdclass={"build_ext": Build, "bdist_wheel": PlatformWheel},
    ext_modules=[
        Extension(
            "renocore.librenocore",
            ["src/renocore/pool.c"],
            depends=[str(p) for p in Path("src/renocore").glob("*") if p.suffix in {".inc", ".h"}],
            extra_compile_args=["-std=c11", "-O3", "-ffp-contract=off", "-g0", "-pthread"],
            extra_link_args=["-pthread"],
            libraries=["m"],
        )
    ],
)
