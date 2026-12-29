# Native Windows x64 with one NVIDIA GPU

Use the x64 MSVC Rust toolchain with a single GeForce GPU. xInfer builds Candle and attention.rs together, including CUDA graphs and native attention kernels. Native Windows tensor parallelism is unavailable because xInfer requires NCCL for multi-rank communication. [FlashInfer officially supports Linux only](https://docs.flashinfer.ai/installation.html). For Linux packages on Windows, see the [WSL2 guide](wsl.md).

## Choose a GeForce target

These are the native Windows x64 build targets for CUDA 13. Check your model in [NVIDIA’s compute capability table](https://developer.nvidia.com/cuda/gpus). The feature selection controls what gets compiled. Individual kernels still depend on the GPU and model format.

| GeForce family | Architecture | `CUDA_COMPUTE_CAP` | Cargo features |
| --- | --- | --- | --- |
| GTX 16 and RTX 20 | Turing | `75` | `cuda` |
| RTX 30 | Ampere | `86` | `cuda,cutlass` |
| RTX 40 | Ada Lovelace | `89` | `cuda,cutlass` |
| RTX 50 | Blackwell | `120` | `cuda,cutlass` |

## Build

Install Git, Rust via rustup, Visual Studio 2022 with **Desktop development with C++** and the Windows SDK, and the [NVIDIA CUDA Toolkit](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-installation-guide-microsoft-windows/index.html). The example uses CUDA 13.0.2 and SM 89. Choose a toolkit that supports your GPU and install a compatible NVIDIA driver.

Open **Developer PowerShell for VS 2022** with x64 tools. Run these commands from the repository root. Keep the checkout path short, for example `C:\src\xinfer`.

```powershell
rustup toolchain install stable-x86_64-pc-windows-msvc
$env:Path = "$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:Path"
Get-Command cl.exe, nvcc.exe
nvcc --version
nvidia-smi --query-gpu=index,name,compute_cap --format=csv
```

Set `CUDA_COMPUTE_CAP` to the target GPU's compute capability without the decimal point. For example, use `89` for 8.9. Set it explicitly when compiling on a machine without a GPU.

```powershell
$env:CUDA_COMPUTE_CAP = '89'
$features = switch ($env:CUDA_COMPUTE_CAP) {
    '75'  { 'cuda' }
    '86'  { 'cuda,cutlass' }
    '89'  { 'cuda,cutlass' }
    '120' { 'cuda,cutlass' }
    default { throw 'Choose a GeForce target from the table.' }
}
cargo +stable-x86_64-pc-windows-msvc build --locked --release --bin xinfer --features $features
.\target\release\xinfer.exe --version
.\target\release\xinfer.exe --help
```

## Run on GPU 0

Replace the model path with your local model directory or GGUF file. Keep the CUDA directories on `PATH` in the shell that launches xInfer.

```powershell
.\target\release\xinfer.exe --m 'C:\models\Qwen3-1.7B' --d 0 --disable-reasoning --prompts 'Write just the name of the capital of France.' --temperature 0 --max-tokens 48
```

To start a local API server instead, run the following command.

```powershell
.\target\release\xinfer.exe --m 'C:\models\Qwen3-1.7B' --d 0 --server 127.0.0.1:8000
```

Check the server from a second PowerShell window with `Invoke-RestMethod http://127.0.0.1:8000/v1/models`.

## Troubleshooting

- If the linker cannot find `cuda.lib`, `cudart.lib` or `cublas.lib`, verify that `$env:CUDA_PATH` points to the toolkit root containing `include\cuda.h` and `lib\x64`. Use a matching x64 compiler.
- For missing runtime DLLs, use `dumpbin /dependents .\target\release\xinfer.exe` to check the exact filenames. CUDA 13 puts runtime DLLs in `bin\x64` on Windows. The NVIDIA driver supplies `nvcuda.dll`. Keep the toolkit and driver versions compatible.
- If compilation runs out of memory, set `$env:CUDAFORGE_THREADS = '2'` and `$env:CARGO_BUILD_JOBS = '2'` before building again.
