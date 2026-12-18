"""Create the lab project's isolated Python environment using an existing Python 3.11."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-variant", choices=("cu126", "cpu"), default="cu126")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11) or sys.platform != "linux":
        parser.error("Run this installer with an existing Linux Python 3.11 interpreter")
    environment = ROOT / ".venv-lab"
    python = environment / "bin/python"
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "torch==2.10.0", "torchvision==0.25.0",
                    "--index-url", f"https://download.pytorch.org/whl/{args.torch_variant}"], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT / "hpc/requirements.txt")], check=True)
    subprocess.run([str(python), "-m", "pip", "check"], check=True)
    freeze = subprocess.run([str(python), "-m", "pip", "freeze"], check=True, capture_output=True, text=True)
    (environment / "installed.freeze.txt").write_text(freeze.stdout)
    print(f"Environment ready: {python}", flush=True)


if __name__ == "__main__":
    main()
