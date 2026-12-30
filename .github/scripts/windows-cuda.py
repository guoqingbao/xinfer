"""Install NVIDIA's CUDA redistributables on Windows CI and package the CLI."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile

CUDA = "13.0.2"
MANIFEST_SHA256 = "fce66717a81c510ffeb89ecc3e79849ab34af3b80139f750876d9033e31d71c2"
ROOT = Path(os.environ["CUDA_PATH"]).resolve()
COMPONENTS = (
    "cuda_cccl", "cuda_crt", "cuda_cudart", "cuda_nvcc", "libnvvm",
    "cuda_nvrtc", "libcublas", "libcurand", "libnvjitlink",
)
# Include libraries loaded dynamically by cudarc as well as direct MSVC imports.
RUNTIME = (
    "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll", "curand64_10.dll",
    "nvJitLink_130_0.dll", "nvrtc64_130_0.dll", "nvrtc-builtins64_130.dll",
)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(relative_path, target, checksum):
    url = "https://developer.download.nvidia.com/compute/cuda/redist/" + relative_path
    print(url, flush=True)
    subprocess.run(["curl.exe", "-fsSL", "--retry", "4", url, "-o", target], check=True)
    if sha256(target) != checksum:
        raise ValueError(f"SHA256 mismatch for {relative_path}")


def install():
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "manifest.json"
        download(f"redistrib_{CUDA}.json", manifest, MANIFEST_SHA256)
        components = json.loads(manifest.read_bytes())
        archive = Path(tmp) / "component.zip"
        for name in COMPONENTS:
            item = components[name]["windows-x86_64"]
            download(item["relative_path"], archive, item["sha256"])
            with zipfile.ZipFile(archive) as z:
                for entry in z.infolist():
                    if entry.is_dir():
                        continue
                    # Merge the per-component top-level directories into one toolkit.
                    dest = ROOT.joinpath(*PurePosixPath(entry.filename).parts[1:]).resolve()
                    if not dest.is_relative_to(ROOT):
                        raise ValueError(f"Invalid archive path {entry.filename}")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(entry) as src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            archive.unlink()
    with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as env:
        for sub in ("bin", "bin/x64", "nvvm/bin"):
            print(ROOT / sub, file=env)


def report(archive):
    checksum = sha256(archive)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        print(f"SHA256 of `{archive.name}` is `{checksum}`", file=summary)


def package():
    version = tomllib.loads(Path("Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    sm = os.environ["CUDA_COMPUTE_CAP"]
    archive = Path("dist") / f"xinfer-{version}-windows-x64-sm{sm}.zip"
    archive.parent.mkdir(exist_ok=True)
    runtime = archive.with_name(f"xinfer-cuda-{CUDA}-windows-x64.zip")
    libs = ROOT / "bin/x64"
    # All SM builds use the same pinned redistributables. Include the hashes
    # so upgrades can reuse the DLLs from older, self-contained installations.
    manifest = {"archive": runtime.name, "dlls": {dll: sha256(libs / dll) for dll in RUNTIME}}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(Path(os.environ["CARGO_TARGET_DIR"]) / "release/xinfer.exe", "xinfer.exe")
        z.writestr("cuda-runtime.json", json.dumps(manifest, indent=2))
        z.write("LICENSE.txt")
        z.writestr("build.txt", f"xInfer {version} ({os.environ['GITHUB_SHA']})\n"
                   f"CUDA {CUDA}, SM {sm}, features {os.environ['FEATURES']}\n")
    report(archive)
    if os.environ.get("PACKAGE_CUDA", "").lower() == "true":
        with zipfile.ZipFile(runtime, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for dll in RUNTIME:
                z.write(libs / dll, dll)
            z.write(ROOT / "LICENSE", "CUDA-LICENSE.txt")
        report(runtime)


if __name__ == "__main__":
    {"install": install, "package": package}[sys.argv[1]]()
