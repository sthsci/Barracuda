"""Check tools and shared paths on the login node; --gpu belongs in a GPU job."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import load_config, sha256, within
from hpc.workflow import python_path, resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/segmentation.json")
    parser.add_argument("--resources", type=Path, default=ROOT / "configs/hpc_channels.json")
    args = parser.parse_args()
    config = load_config(args.config)
    r = resources(args.resources)
    device = config["cellpose"]["device"]
    if device not in ("cuda", "cpu"):
        parser.error("HPC inference must use cuda or cpu")
    if device == "cpu" and (args.gpu or r["gpu_type"] is not None):
        parser.error("CPU inference must not request --gpu or gpu_type")
    if r["cpus"] < config["cellpose"]["cpu_threads"]:
        parser.error("Requested CPUs are below configured worker threads")
    commands = ("sbatch", "squeue", "sacct") if r["scheduler"] == "slurm" else ("qsub", "qstat")
    report = {"scheduler": r["scheduler"], "device": device, **{c: shutil.which(c) for c in commands},
              "partition": r.get("partition"), "account": r["account"],
              "python": str(python_path(r)), "free_gb": shutil.disk_usage(ROOT).free / 1024**3,
              "videos": len(list(within(ROOT, config["data_root"]).glob("*/*/*.nd2")))}
    report["model_checksum_ok"] = sha256(within(ROOT, config["cellpose"]["weights"])) == config["cellpose"]["weights_sha256"]
    if args.gpu:
        import torch
        report["cuda_available"] = torch.cuda.is_available()
        if report["cuda_available"]:
            report["gpu"] = torch.cuda.get_device_name()
            report["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(json.dumps(report, indent=2))
    ok = all(report[c] for c in commands) and Path(report["python"]).is_file() and report["model_checksum_ok"] and report["videos"] > 0
    if args.gpu:
        ok = ok and report["cuda_available"]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
