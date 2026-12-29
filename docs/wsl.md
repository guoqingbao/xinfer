# Running xInfer in WSL2

Use the Linux binary or Python wheel inside your WSL2 distribution. For a native Windows executable, follow the [MSVC instructions](windows.md).

## GPU and runtime checks

Install the [NVIDIA Windows driver for WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) on the host. In the Linux shell run

```bash
nvidia-smi
ls -l /usr/lib/wsl/lib/libcuda.so.1
ldconfig -p | grep -E 'libnccl|libcurand'
```

- If the GPU is missing in WSL, check the host driver and WSL installation first. Avoid installing a Linux display driver in WSL. A toolkit stub or a Linux compatibility driver ahead of the projected driver can cause `CUDA_ERROR_NO_DEVICE`.
- For the Linux release builds with NCCL, install the [NCCL runtime](https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html) for your distribution and CUDA version. The Debian/Ubuntu package is `libnccl2`. The runtime name is `libnccl.so.2` even with CUDA 12 or 13. Building with `nccl` also requires the development package.
- xInfer checks the WSL driver path before generic CUDA names. The Python wheel adds its private CUDA libraries to the runner's search path. On an older installation, try the following temporary setting before starting Python.

```bash
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Check the Python wheel and its runner

Use the same Python interpreter for installation and launch. The runner uses the wheel’s cuBLAS, cuBLASLt and CUDA Runtime libraries. The NVIDIA driver, cuRAND and NCCL runtime must also be available in the Linux environment.

```bash
python -c 'import sys, xinfer; print(sys.executable, xinfer.__file__)'
python -m xinfer.server --m /path/to/local/model --d 0 --host 127.0.0.1 --port 8000
```

Once the model loads, check `curl http://127.0.0.1:8000/v1/models` in another Linux shell. If startup fails, compare the logged runner path with the package directory printed above. A successful Python import alone does not exercise the GPU runner.

## Model downloads

Use a trusted Hugging Face-compatible mirror if the default endpoint is unreachable. Set the variable before launching xInfer.

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

This applies to metadata, tokenizers, templates, draft models, safetensors and GGUF shards. A custom endpoint does not receive your cached Hugging Face token automatically. Use `unset HF_ENDPOINT` to return to the default endpoint.

## Comparing GGUF speeds

For a 24 GB RTX 4090 choose the SM 89 build. Start with the default KV cache if the model and intended context fit. `turbo4` reduces KV memory and can add decode overhead. It does not change the quantization of the model weights. Compare the same GGUF file, prompt, generated length and batch size after warmup. Report prefill and decode separately.
