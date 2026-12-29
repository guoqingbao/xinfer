from .xinfer import *

__doc__ = xinfer.__doc__
if hasattr(xinfer, "__all__"):
    __all__ = xinfer.__all__


def _runner_env():
    """Build the Linux runner's search path without changing the Python process."""
    import os
    from pathlib import Path

    env = os.environ.copy()
    paths = []
    wsl = Path("/usr/lib/wsl/lib")
    if (wsl / "libcuda.so.1").is_file():
        paths.append(str(wsl))

    # maturin installs the shared libraries beside the package. Older wheels
    # and some repackagers put them inside the package instead.
    package = Path(__file__).resolve().parent
    for directory in (package.parent / "xinfer.libs", package / "xinfer.libs"):
        if directory.is_dir():
            paths.extend(_runner_lib_paths(directory))

    if paths:
        if env.get("LD_LIBRARY_PATH"):
            paths.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    return env


def _runner_lib_paths(directory):
    import re
    import tempfile
    from pathlib import Path

    # The embedded CLI needs the original SONAMEs, while auditwheel appends
    # hashes to the copies used by the extension. Keep aliases private to this
    # process and wheel. TemporaryDirectory cleans them up at interpreter exit.
    if directory not in _runner_aliases:
        aliases = tempfile.TemporaryDirectory(prefix="xinfer-libs-")
        for library in sorted(directory.glob("lib*.so*")):
            if not library.is_file():
                continue
            name = re.sub(r"-[a-fA-F0-9]{8,}(?=\.so(?:\.|$))", "", library.name)
            # The ELF loader asks for libcublas.so.12 while cudarc tries
            # libcublas.so first. Both must resolve to the same bundled file.
            for alias in (name, name.partition(".so")[0] + ".so"):
                target = Path(aliases.name) / alias
                if not (directory / alias).exists() and not target.is_symlink():
                    target.symlink_to(library)
        _runner_aliases[directory] = aliases
    return [_runner_aliases[directory].name, str(directory)]


_runner_aliases = {}
