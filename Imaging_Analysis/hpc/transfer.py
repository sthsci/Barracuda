"""Prepare the portable code archive, or explicitly push inputs / pull results over SSH."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import atomic_json, read_json, sha256, within


def code_files():
    paths = [p for p in ROOT.glob("*.py")] + [p for p in ROOT.glob("*.md")] + [ROOT / ".gitignore"]
    paths += list(ROOT.glob("*.command"))
    for folder, suffixes in (("configs", {".json", ".md"}), ("hpc", {".py", ".sh", ".txt", ".md", ".bsub", ".command"}),
                             ("viewer", {".js", ".html", ".css", ".md"}), ("tests", {".py", ".cjs"})):
        paths += [p for p in (ROOT / folder).iterdir() if p.is_file() and p.suffix in suffixes]
    return sorted(set(paths))


def prepare(code_only=False):
    folder = ROOT / "dist"
    folder.mkdir(exist_ok=True)
    paths = code_files()
    with tarfile.open(folder / "Imaging_Analysis-code.tar.gz", "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    full = paths if code_only else paths + [ROOT / "models/cpsam_v2"] + sorted((ROOT / "time-lapse-imaging_data").glob("*/*/*.nd2"))
    if not all(p.is_file() for p in full):
        raise ValueError("Model weights and source videos must be present before preparing transfer")
    relative = [p.relative_to(ROOT).as_posix() for p in full]
    if any("\n" in name or "\r" in name for name in relative):
        raise ValueError("Transfer paths must not contain newlines")
    (folder / "transfer_files.txt").write_text("\n".join(relative + ["dist/transfer_manifest.json", "dist/transfer_files.txt"]) + "\n")
    manifest = {"code_only": code_only, "files": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in full]}
    atomic_json(folder / "transfer_manifest.json", manifest)
    print(f"Code archive: {folder / 'Imaging_Analysis-code.tar.gz'}\nInputs: {len(full)} files, {sum(p.stat().st_size for p in full)/1024**3:.2f} GiB")


def transfer(direction, host, remote, execute=False, run="segmentation_001", control_path=None):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9_.-]*", host):
        raise ValueError("Use user@host (SSH aliases are accepted as the host)")
    remote = remote.removeprefix("~/").rstrip("/")
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", remote) or remote in ("", ".", "/") or ".." in Path(remote).parts:
        raise ValueError("Use a simple remote project directory")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run):
        raise ValueError("Use a simple run folder name")
    ssh = ["ssh"]
    if control_path is not None:
        control_path = Path(control_path).expanduser()
        if not control_path.is_socket():
            raise ValueError("The authenticated SSH control socket is unavailable; reconnect first")
        ssh += ["-S", str(control_path), "-o", "BatchMode=yes"]
    rsync = ["rsync", "-a", "--partial", "--checksum", "--progress"]
    if control_path is not None:
        rsync += ["-e", shlex.join(ssh)]
    if direction == "push":
        listing = ROOT / "dist/transfer_files.txt"
        if not listing.is_file():
            raise ValueError("Run transfer.py prepare first")
        commands = [ssh + [host, "mkdir -p -- " + shlex.quote(remote)],
                    rsync + ["--files-from=" + str(listing), str(ROOT) + "/", f"{host}:{remote}/"]]
    else:
        destination = ROOT / "results" / run
        commands = [rsync + ["--exclude=review/", "--exclude=dry_runs/",
                     f"{host}:{remote}/results/{run}/", str(destination) + "/"]]
        if execute:
            destination.mkdir(parents=True, exist_ok=True)
    for command in commands:
        print(shlex.join(command), flush=True)
        if execute:
            subprocess.run(command, check=True)
    if not execute:
        print("Preview only; no connection made. Add --execute to transfer.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify", "push", "pull"))
    parser.add_argument("--host", default="eu23@imperial")
    parser.add_argument("--remote", default="FUCK_IT")
    parser.add_argument("--run", default="segmentation_001")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--code-only", action="store_true", help="Prepare scripts/configuration only; reuse existing remote images and model")
    parser.add_argument("--control-path", type=Path, help="Reuse an already authenticated SSH connection")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.code_only)
    elif args.command == "verify":
        manifest = read_json(ROOT / "dist/transfer_manifest.json")
        invalid = [row["path"] for row in manifest["files"]
                   if not within(ROOT, row["path"]).is_file() or sha256(within(ROOT, row["path"])) != row["sha256"]]
        print(json.dumps({"checked_files": len(manifest["files"]), "invalid_files": invalid}, indent=2))
        sys.exit(1 if invalid else 0)
    else:
        transfer(args.command, args.host, args.remote, args.execute, args.run, args.control_path)


if __name__ == "__main__":
    main()
