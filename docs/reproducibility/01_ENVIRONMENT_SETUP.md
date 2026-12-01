# Environment setup

## Verified machine state (2026-12-01)
The named Conda environment `btp-repro` exists. Running Python inside it reported Python 3.10.22, PyTorch 2.1.0+cu121, PyTorch CUDA 12.1, CUDA available, and NVIDIA GeForce RTX 4080. `nvidia-smi` reported driver 570.211.01. GCC inside that environment is 14.3.0.

The active base shell is different: Python 3.13.9, no PyTorch import, CUDA toolkit 12.0, system GCC 13.3.0. These are not the project environment. `conda env export --from-history` records Python 3.10 plus CUDA compiler/runtime packages; the full installed package listing is local `requirements.txt`, but it contains machine-local editable/wheel references and should not be installed verbatim on another host.

## Activate and inspect
```bash
conda activate btp-repro
python --version
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU")'
nvidia-smi
nvcc --version
gcc --version
python -m pip freeze
```

The recorded environment is evidence of this machine at audit time, not a guarantee that another system will match. Native point-cloud extensions can depend on compiler, CUDA, and PyTorch ABI compatibility.
