"""Clear the authorized, regenerable HPC3y caches without removing environments."""
import os
from pathlib import Path
import shutil
import subprocess

from migrate_artifacts import sha256


ROOT = Path("/data/homezvol2/ynkim4")
GEOMETRY = ROOT / ".conda/envs/simplefold-geometry/bin/python"
TARGETS = (
    "ml-simplefold-mixed-train-run/artifacts/conda-cache-geometry",
    "ml-simplefold/artifacts/pip-cache",
    "ml-simplefold-receptor-core-train/artifacts/pip-cache",
    "ml-simplefold-mixed-train-run/artifacts/pip-cache",
    "ml-simplefold-cameo22-benchmark/artifacts/environment/apptainer-cache",
    ".cache/models--boltzgen--boltzgen-1",
    ".cache/datasets--boltzgen--inference-data",
    ".cache/huggingface",
    ".cache/conda",
    ".cache/pip",
    ".cache/torch",
    ".cache/matplotlib",
    ".cache/cuequivariance-triton",
)


def geometry_smoke():
    subprocess.run(
        [str(GEOMETRY), "-c",
         "import mmtbx.validation, iotbx.pdb, gemmi, hydra; "
         "from mmtbx.rotamer.rotamer_eval import RotamerEval; "
         "from mmtbx.rotamer.ramachandran_eval import RamachandranEval; "
         "RotamerEval(); RamachandranEval(); print('Geometry environment passed')"],
        check=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1"),
    )


def main():
    job_id = os.environ["SLURM_JOB_ID"]
    if os.getuid() != ROOT.stat().st_uid:
        raise RuntimeError("Use the ynkim4 account")
    jobs = subprocess.check_output(
        ["squeue", "-h", "-u", "ynkim4", "-o", "%i|%j|%Z"], text=True,
    ).splitlines()
    for job in jobs:
        identifier, name, directory = job.split("|", 2)
        if identifier == job_id:
            continue
        # The BioEmu agent is archiving its own files. Its cache stays outside this cleanup.
        if name == "bioemu2-home-archive" and directory == "/pub/ynkim4/bioemu2/analysis":
            continue
        raise RuntimeError(f"Review active job before removing caches: {job}")

    paths = [ROOT / target for target in TARGETS]
    paths = [path for path in paths if path.exists() or path.is_symlink()]
    for path in paths:
        if path.resolve() != path or not path.is_dir():
            raise RuntimeError(f"Expected a real cache directory: {path}")

    # Conda hard links remain valid after unlinking the cache. Symlinks do not.
    environments = ROOT / ".conda/envs"
    for base, dirs, files in os.walk(environments):
        for name in dirs + files:
            link = Path(base) / name
            if not link.is_symlink():
                continue
            destination = link.resolve()
            if any(destination == path or path in destination.parents for path in paths):
                raise RuntimeError(f"Environment still needs {link} -> {destination}")

    image = Path("/pub/ynkim4/ml-simplefold/artifacts/tools/openstructure/openstructure-2.12.0.sif")
    expected = "7c632488341f643894bbf2dd3f93f65d4a474d910a004a576ac1bc772332e034"
    if sha256(image) != expected:
        raise RuntimeError("The OpenStructure runtime on /pub did not verify")
    print(f"Verified canonical CAMEO runtime: {image}", flush=True)

    geometry_smoke()
    for path in paths:
        shutil.rmtree(path)
        print(f"REMOVED {path}", flush=True)
    geometry_smoke()
    subprocess.run(["df", "-h", str(ROOT)], check=True)


if __name__ == "__main__":
    main()
