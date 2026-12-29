"""Move legacy SimpleFold home artifacts to verified project storage on HPC3y."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from migrate_artifacts import migrate, sha256


HOME_ROOT = Path("/data/homezvol2/ynkim4")
ARTIFACT_ROOT = Path("/pub/ynkim4/ml-simplefold/artifacts")
CHECKOUT = re.compile(
    r"ml-simplefold(?:-activin-a|-bmp6-refine-20261014(?:-r2)?|-bmp90(?:-[a-z0-9]+)*"
    r"|-cameo22-benchmark|-mixed-train(?:-run)?|-multimer-train"
    r"|-receptor-core-train|-refine-bmp4)?"
)
RUN_TREES = {
    "refinement-stage", "refinement-home/runs", "transfer-stage/runs",
    "transfer-stage", "remote-runs", "training-checks", "geometry-staging",
    "receptor-core-geometry-staging",
}
ARCHIVE_TREES = {
    "bmp90", "geometry-inputs", "receptor-core-geometry-inputs",
    "refinement-inputs", "transfers",
}


def conflicts(source, destination):
    """Keep distinct historical versions out of the canonical run directory."""
    if destination.is_symlink() or not destination.is_dir():
        return destination.exists() or destination.is_symlink()
    for path in source.rglob("*"):
        target = destination / path.relative_to(source)
        if target.is_symlink():
            return True
        if path.is_dir():
            if target.exists() and not target.is_dir():
                return True
        elif target.exists() and (
            not target.is_file() or target.stat().st_size != path.stat().st_size
            or sha256(target) != sha256(path)
        ):
            return True
    return False


def simplify(source, destination, job_id):
    if not source.exists() and not source.is_symlink():
        return
    if source.is_symlink() or not source.is_dir():
        raise RuntimeError(f"Expected a real artifact directory: {source}")
    archive = ARTIFACT_ROOT / "archive/home-artifacts" / source.relative_to(HOME_ROOT)
    if destination is None or conflicts(source, destination):
        destination = archive
    source_id = hashlib.sha256(str(source).encode()).hexdigest()[:12]
    report = migrate(source, destination, f"{job_id}-{source_id}")
    print("RESULT " + json.dumps({k: v for k, v in report.items() if k != "files"}), flush=True)
    if report["state"] != "migrated":
        raise RuntimeError(f"Migration requires follow-up: {source}")


def run():
    job_id = os.environ["SLURM_JOB_ID"]
    if not (ARTIFACT_ROOT / "runs").is_dir():
        raise RuntimeError(f"Check the project storage mount: {ARTIFACT_ROOT}")
    active = subprocess.check_output(
        ["squeue", "-h", "-u", "ynkim4", "-o", "%i"], text=True,
    ).split()
    if any(job != job_id for job in active):
        raise RuntimeError(f"Check other jobs before moving shared project inputs: {active}")

    errors = []
    for checkout in sorted(HOME_ROOT.iterdir()):
        if not CHECKOUT.fullmatch(checkout.name) or checkout.is_symlink():
            continue
        artifacts = checkout / "artifacts"
        if artifacts.is_symlink() or not artifacts.is_dir():
            continue
        if subprocess.check_output(
            ["git", "-C", str(checkout), "ls-files", "--", "artifacts"], text=True,
        ).strip():
            raise RuntimeError(f"Tracked artifacts in {checkout}")
        # Process the nested run directories before their parent containers.
        for relative in sorted(RUN_TREES, key=lambda name: (-name.count("/"), name)):
            source = artifacts / relative
            if not source.is_dir() or source.is_symlink():
                continue
            for child in sorted(source.iterdir()):
                if child.is_dir() and not child.is_symlink() and child.name.isdecimal():
                    try:
                        simplify(child, ARTIFACT_ROOT / "runs" / child.name, job_id)
                    except (OSError, RuntimeError) as error:
                        errors.append(str(error))
                        print(f"KEPT {child}: {error}", flush=True)
            try:
                source.rmdir()
            except OSError:
                # Archive non-run entries once their run children have been moved.
                if not any(p.name.isdecimal() and p.is_dir() for p in source.iterdir()):
                    try:
                        simplify(source, None, job_id)
                    except (OSError, RuntimeError) as error:
                        errors.append(str(error))
                        print(f"KEPT {source}: {error}", flush=True)
        for relative in sorted(ARCHIVE_TREES | {"geometry-cache", "refinement-home"}):
            source = artifacts / relative
            try:
                if relative == "refinement-home" and (source / "runs").exists():
                    continue
                destination = (
                    ARTIFACT_ROOT / "analysis-cache/training-geometry-v1"
                    if relative == "geometry-cache" else None
                )
                simplify(source, destination, job_id)
            except (OSError, RuntimeError) as error:
                errors.append(str(error))
                print(f"KEPT {source}: {error}", flush=True)

    if errors:
        raise SystemExit(f"{len(errors)} trees require follow-up. Inspect KEPT messages.")


if __name__ == "__main__":
    run()
