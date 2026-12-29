""""Build SkeAI's C++ engine extension on supported host platforms."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


def find_compiler() -> list[str]:
    configured = os.environ.get("CXX")
    if configured:
        command = shlex.split(configured)
        if command and (Path(command[0]).exists() or shutil.which(command[0])):
            return command
        raise RuntimeError(
            f"C++ compiler from CXX was not found: {configured!r}"
        )

    for candidate in ("c++", "clang++", "g++"):
        compiler = shutil.which(candidate)
        if compiler:
            return [compiler]

    raise RuntimeError(
        "No C++ compiler found. Install a C++17 compiler or set CXX."
    )


def _library_link_argument(library: str) -> str:
    """Convert a Python import-library filename into a linker -l name."""
    name = Path(library).name

    # MinGW import libraries use libpythonXY.dll.a. Strip the full compound
    # suffix before the generic .a suffix, otherwise the result is
    # pythonXY.dll and the linker searches for a non-existent library.
    for suffix in (".dll.a", ".dylib", ".so", ".a"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    else:
        raise RuntimeError(f"Unsupported Python library name: {library}")

    if name.startswith("lib"):
        name = name[3:]
    if not name:
        raise RuntimeError(f"Invalid Python library name: {library}")
    return name


def find_python_library() -> tuple[str, str]:
    libdir_value = sysconfig.get_config_var("LIBDIR")
    if not libdir_value:
        raise RuntimeError("Python library directory (LIBDIR) is unavailable.")

    libdir = Path(libdir_value)
    configured_names = [
        sysconfig.get_config_var("LDLIBRARY"),
        sysconfig.get_config_var("LIBRARY"),
    ]
    candidates = [libdir / name for name in configured_names if name]

    # Some Windows Python builds report the runtime DLL instead of its
    # MinGW import archive. Look for the corresponding import archive too.
    for candidate in list(candidates):
        if candidate.suffix.lower() == ".dll":
            candidates.extend(
                [
                    candidate.with_name(f"lib{candidate.stem}.dll.a"),
                    candidate.with_suffix(".lib"),
                ]
            )

    library_path = next((path for path in candidates if path.is_file()), None)
    if library_path is None:
        expected = ", ".join(str(path) for path in candidates) or "(none reported)"
        raise RuntimeError(
            "Python import library was not found. Checked: " + expected
        )

    if library_path.name.lower().endswith(".lib"):
        # MSVC-style import libraries are passed as absolute paths.
        return str(libdir), str(library_path)

    return str(libdir), _library_link_argument(library_path.name)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "cpp" / "skeai_engine.cpp"
    package_dir = root / "src" / "skeai"

    if not source.is_file():
        raise FileNotFoundError(f"C++ engine source not found: {source}")
    package_dir.mkdir(parents=True, exist_ok=True)

    extension_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    include_dir = sysconfig.get_config_var("INCLUDEPY")
    if not extension_suffix:
        raise RuntimeError("Python EXT_SUFFIX is unavailable.")
    if not include_dir or not Path(include_dir).is_dir():
        raise RuntimeError(f"Python include directory is unavailable: {include_dir}")

    is_windows = os.name == "nt" or sys.platform.startswith("win")
    python_libdir, python_library = find_python_library()

    # Remove stale builds from previous Python/platform ABIs, while keeping
    # the extension that this invocation is about to create.
    output = package_dir / f"_cpp{extension_suffix}"
    for pattern in ("_cpp*.so", "_cpp*.pyd", "_cpp*.dylib"):
        for existing in package_dir.glob(pattern):
            if existing != output:
                existing.unlink()

    command = find_compiler() + [
        "-std=c++17",
        "-O3",
        "-shared",
        f"-I{include_dir}",
    ]

    if not is_windows:
        command.append("-fPIC")

    command.extend(
        shlex.split(sysconfig.get_config_var("CXXFLAGS") or "")
    )
    command.extend(shlex.split(os.environ.get("CXXFLAGS", "")))
    command.extend([str(source), "-o", str(output), f"-L{python_libdir}"])

    if not is_windows:
        command.append(f"-Wl,-rpath,{python_libdir}")

    # Keep the import library after the source/object inputs for linkers that
    # resolve libraries from left to right.
    if python_library.lower().endswith(".lib"):
        command.append(python_library)
    else:
        command.append(f"-l{python_library}")

    print("Building SkeAI C++ engine:", flush=True)
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)

    print(f"Python library directory: {python_libdir}", flush=True)
    print(f"Python link library: {python_library}", flush=True)
    print(f"Built: {output}", flush=True)


if __name__ == "__main__":
    main()
