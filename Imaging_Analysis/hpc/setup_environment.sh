#!/bin/bash
# Creates an isolated Linux environment; never installs into the active base environment.
set -euo pipefail
pipeline_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
pipeline_env="$pipeline_root/hpc/.venv"
torch_variant=${1:-cpu}
case "$torch_variant" in cu126|cu128|cu130|cpu) ;; *) echo 'Choose cu126, cu128, cu130 or cpu.' >&2; exit 2 ;; esac
if [[ $(uname -s) != Linux ]]; then echo 'This recipe targets Linux HPC. Use the local viewer launcher on the Mac.' >&2; exit 2; fi
conda_executable=${CONDA_EXE:-$(command -v conda || true)}
if [[ -z "$conda_executable" && -x "$HOME/miniforge3/bin/conda" ]]; then
  conda_executable="$HOME/miniforge3/bin/conda"
fi
if [[ ! -x "$pipeline_env/bin/python" ]]; then
  if [[ -z "$conda_executable" ]]; then echo 'Activate Miniforge or load Conda before running this installer.' >&2; exit 2; fi
  "$conda_executable" create --yes --prefix "$pipeline_env" --channel conda-forge python=3.11 pip
fi
"$pipeline_env/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Expected Python 3.11"'
"$pipeline_env/bin/python" -m pip install --upgrade --force-reinstall 'torch==2.10.0' 'torchvision==0.25.0' --index-url "https://download.pytorch.org/whl/$torch_variant"
"$pipeline_env/bin/python" -m pip install --requirement "$pipeline_root/hpc/requirements.txt"
"$pipeline_env/bin/python" -m pip check
"$pipeline_env/bin/python" -m pip freeze > "$pipeline_env/installed.freeze.txt"
"$pipeline_env/bin/python" -c 'import nd2, cellpose.models, torch; from importlib.metadata import version; print("Cellpose",version("cellpose"),"PyTorch",torch.__version__,"CUDA wheel",torch.version.cuda)'
printf '\nEnvironment ready: %s\n' "$pipeline_env"
