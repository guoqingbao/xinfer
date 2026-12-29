# Running xInfer in WSL2

Use the Linux binary or Python wheel inside your WSL2 distribution. For a native Windows executable, follow the [MSVC instructions](windows.md).

## GPU and runtime checks

Install the [NVIDIA Windows driver for WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) on the host. In the Linux shell run

```bash
nvidia-smi
ls -l /usr/lib/wsl/lib/libcuda.so.1
ldconfig -p | grep libnccl
```

- If the GPU is missing in WSL, check the host driver and WSL installation first. Avoid installing a Linux display driver in WSL. A toolkit stub or a Linux compatibility driver ahead of the projected driver can cause `CUDA_ERROR_NO_DEVICE`.
- For the Linux release builds with NCCL, install the [NCCL runtime](https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html) for your distribution and CUDA version. The Debian/Ubuntu package is `libnccl2`. The runtime name is `libnccl.so.2` even with CUDA 12 or 13. Building with `nccl` also requires the development package.
- xInfer checks the WSL driver path before generic CUDA names. The Python wheel adds its private CUDA libraries to the runner's search path. On an older installation, try the following temporary setting before starting Python.

```bash
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Model downloads

Use a trusted Hugging Face-compatible mirror if the default endpoint is unreachable. Set the variable before launching xInfer.

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

This applies to metadata, tokenizers, templates, draft models, safetensors and GGUF shards. A custom endpoint does not receive your cached Hugging Face token automatically. Use `unset HF_ENDPOINT` to return to the default endpoint.

## Comparing GGUF speeds

For a 24 GB RTX 4090 choose the SM 89 build. Start with the default KV cache if the model and intended context fit. `turbo4` reduces KV memory and can add decode overhead. It does not change the quantization of the model weights. Compare the same GGUF file, prompt, generated length and batch size after warmup. Report prefill and decode separately.
