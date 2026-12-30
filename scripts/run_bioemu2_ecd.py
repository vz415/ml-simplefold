"""Sample matched BioEmu2 ECD ensembles or a single follow-up condition."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from bioemu2 import Contact, MSA, PhysicalityFilterMode, Protein, System, load_model, sample_with_embeddings
from bioemu2.embedding_cache import msa_digest
from bioemu2.sampling import sampler_from_preset, write_sampling_output, write_sampling_system
from bioemu2.structure import AllAtomStructure

from bioemu2_dimer import add_dimer, add_fold, dimer_report, fold_report
from structure_clashes import analyze_clashes


PANEL_SHA = "f7f8d780c2faaf8f10872ba3cfdba55af3700c945953aff9775ae2f5d9f5ed07"
COUNT = 10
BATCH_SIZE = 5
SEED = 42


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def distance_report(trajectory, pairs):
    """Compare both arms to the same bounds, also allowing equivalent copies to swap."""
    ca = {(a.residue.chain.chain_id, a.residue.resSeq): a.index
          for a in trajectory.topology.atoms if a.name == "CA"}
    bounds = np.array([p["max_distance"] for p in pairs])
    receptor = np.array([p["receptor"] for p in pairs])
    results = [[] for _ in trajectory]
    for ligand, type_i, type_ii in product(("AB", "BA"), ("CD", "DC"), ("EF", "FE")):
        order = ligand + type_i + type_ii
        mapping = dict(zip("ABCDEF", order))
        left = [ca[mapping[p["receptor"]], p["i"]] for p in pairs]
        right = [ca[mapping[p["ligand"]], p["j"]] for p in pairs]
        distances = 10 * np.linalg.norm(trajectory.xyz[:, left] - trajectory.xyz[:, right], axis=-1)
        for options, row in zip(results, distances, strict=True):
            met = row <= bounds
            fractions = {c: float(met[receptor == c].mean()) for c in "CDEF"}
            options.append(dict(assignment=order, fraction=float(met.mean()), per_site=fractions,
                                weakest=min(fractions.values()), distances_A=row.tolist()))
    return [dict(as_requested=options[0],
                 best_equivalent=max(options, key=lambda x: (x["fraction"], x["weakest"])))
            for options in results]


def predict(model, system, msa, entry, out, conditioned):
    contacts = []
    if conditioned:
        for pair in entry["pairs"]:
            contacts.append(Contact(
                token1=dict(asym_id=pair["receptor"], res_id=pair["i"]),
                token2=dict(asym_id=pair["ligand"], res_id=pair["j"]),
                max_distance=pair["max_distance"],
            ))
        for pair in entry.get("dimer_pairs", []):
            contacts.append(Contact(
                token1=dict(asym_id="A", res_id=pair["i"]),
                token2=dict(asym_id="B", res_id=pair["j"]),
                max_distance=pair["max_distance"],
            ))
        for pair in entry.get("fold_pairs", []):
            contacts.append(Contact(
                token1=dict(asym_id=pair["chain"], res_id=pair["i"]),
                token2=dict(asym_id=pair["chain"], res_id=pair["j"]),
                max_distance=pair["max_distance"],
            ))
    write_sampling_system(system, mode="structure", contacts=contacts, out=out)
    structure = AllAtomStructure.from_system(system, mode="structure", contacts=contacts)
    if contacts:
        thresholds = structure.contact_threshold
        offsets = {}
        start = 0
        for chain in system.chain_ids:
            offsets[chain] = start
            start += len(entry["chains"][chain])
        if int(torch.count_nonzero(thresholds)) != 2 * len(contacts):
            raise ValueError("Unexpected number of contact features")
        for contact in contacts:
            i, j = [offsets[t.asym_id] + t.res_id - 1 for t in (contact.token1, contact.token2)]
            if thresholds[i, j].item() != contact.max_distance:
                raise ValueError(f"Contact mismatch for {contact}")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    start = time.monotonic()
    print(out.name, "embedding", len(contacts), "contacts", time.ctime())
    embeddings = model.embed(system, msa=msa, mode="structure", contacts=contacts)
    torch.cuda.synchronize()
    embedded = time.monotonic()
    print(out.name, "sampling", time.ctime())
    trajectory = sample_with_embeddings(
        system, embeddings, model=model, sampler=sampler_from_preset("edm", mode="structure", num_steps=200),
        num_samples=COUNT, batch_size=BATCH_SIZE, seed=SEED, progress=True,
    )
    sampled = time.monotonic()
    del embeddings
    if len(trajectory) != COUNT or not np.isfinite(trajectory.xyz).all():
        raise ValueError("Invalid sample count or coordinates")
    sequences = {c.chain_id: "".join(r.code for r in c.residues) for c in trajectory.topology.chains}
    if sequences != entry["chains"]:
        raise ValueError("Predicted chains differ from requested construct")
    write_sampling_output(trajectory, system=system, mode="structure", contacts=contacts,
                          out=out, physicality_filter=PhysicalityFilterMode.HIGH_QUALITY)
    reports = json.loads((out / "physicality.json").read_text())
    rows = distance_report(trajectory, entry["pairs"])
    if "dimer_pairs" in entry:
        atoms = {(a.residue.chain.chain_id, a.residue.resSeq, a.name): a.index
                 for a in trajectory.topology.atoms
                 if a.name in ("CA", "SG") and a.residue.chain.chain_id in ("A", "B")}
        for row, xyz in zip(rows, trajectory.xyz, strict=True):
            coords = {k: 10*xyz[i] for k, i in atoms.items()}
            row["dimer"] = dimer_report(coords, entry["dimer_pairs"])
            if "fold_pairs" in entry:
                row["fold"] = fold_report(coords, entry["fold_pairs"])
    components = dict(zip("ABCDEF", [name for name in entry["target"].split("_") for _ in range(2)]))
    for i, row in enumerate(rows):
        path = out / f"sample_{i+1:02d}.pdb"
        trajectory[i].save_pdb(str(path))
        clashes = analyze_clashes(path, components)
        row.update(sample=i+1, file=path.name, physicality=reports[i], clashes=clashes["clash_count"],
                   interchain_clashes=clashes["interchain_clash_count"],
                   clashes_per_1000=clashes["clashes_per_1000_heavy_atoms"])
    summary = dict(contacts=len(contacts), embedding_s=embedded-start, sampling_s=sampled-embedded,
                   passed=sum(r["status"] == "passed" for r in reports),
                   bound_fraction=float(np.mean([r["best_equivalent"]["fraction"] for r in rows])),
                   mean_interchain_clashes=float(np.mean([r["interchain_clashes"] for r in rows])))
    if "dimer_pairs" in entry:
        summary.update(interface_contacts=len(entry["pairs"]), dimer_contacts=len(entry["dimer_pairs"]),
                       dimer_fraction=float(np.mean([r["dimer"]["met"] for r in rows])) / len(entry["dimer_pairs"]),
                       median_sulfur_A=float(np.median([r["dimer"]["sulfur_distance_A"] for r in rows])))
    if "fold_pairs" in entry:
        summary.update(fold_contacts=len(entry["fold_pairs"]),
                       fold_fraction=float(np.mean([r["fold"]["met"] for r in rows])) / len(entry["fold_pairs"]))
    print(out.name, summary)
    write_json(out / "metrics.json", dict(summary=summary, samples=rows))
    return summary


def main():
    parser = argparse.ArgumentParser()
    condition = parser.add_mutually_exclusive_group()
    condition.add_argument("--bioemu2-dimer", dest="arm", action="store_const", const="dimer")
    condition.add_argument("--bioemu2-fold", dest="arm", action="store_const", const="fold")
    args = parser.parse_args()
    root = Path(os.environ["SIMPLEFOLD_ARTIFACT_DIR"])
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    name = "bioemu2-" + PANEL_SHA[:16]
    panel = root / "analysis/ecd-scoring-study" / name / (name + ".json")
    contents = panel.read_bytes()
    if hashlib.sha256(contents).hexdigest() != PANEL_SHA:
        raise ValueError("Study inputs changed")
    entry = json.loads(contents)[task]
    if args.arm:
        entry = add_dimer(entry)
        if args.arm == "fold":
            entry = add_fold(entry)
    job = os.environ["SLURM_JOB_ID"]
    out = root / "runs" / job
    out.mkdir()
    write_json(out / "input.json", entry)
    print(job, task, entry["target"], out, time.ctime())
    chains = entry["chains"]
    system = System([Protein(sequence=chains[c], asym_ids=[c, mate]) for c, mate in ("AB", "CD", "EF")])
    msa = MSA({c: f">query_{c}\n{seq}\n" for c, seq in chains.items()})
    revision = os.environ["WEIGHTS_REVISION"]
    checkpoint = (Path(os.environ["HF_HOME"]) / "hub/models--microsoft--bioemu2/snapshots"
                  / revision / "checkpoints/bioemu2-preview/checkpoint.ckpt")
    metadata = dict(job=job, array=os.environ["SLURM_ARRAY_JOB_ID"], task=task,
                    target=entry["target"], panel_sha256=PANEL_SHA, weights_revision=revision,
                    bioemu2=os.environ["BIOEMU_REVISION"], study=os.environ["STUDY_REVISION"],
                    msa="query-only", msa_sha256=msa_digest(msa), mode="structure", sampler="edm",
                    steps=200, samples_per_arm=COUNT, batch_size=BATCH_SIZE, initial_seed=SEED,
                    precision="bf16-mixed", torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                    node=os.environ["SLURMD_NODENAME"], arms={})
    if args.arm:
        metadata.update(condition=args.arm, previous_job=entry["previous_job"],
                        input_sha256=hashlib.sha256((out / "input.json").read_bytes()).hexdigest())
    write_json(out / "experiment.json", metadata)
    model = load_model(checkpoint_path=checkpoint, device="cuda", precision=metadata["precision"])
    metadata["recycles"] = model.num_steps_recycle
    arms = (args.arm,) if args.arm else ("baseline", "contacts")
    for arm in arms:
        metadata["arms"][arm] = predict(model, system, msa, entry, out / arm, arm != "baseline")
        write_json(out / "experiment.json", metadata)
    files = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(out.rglob("*")) if p.is_file() and p.suffix in (".json", ".yaml", ".pdb", ".cif")}
    write_json(out / "manifest.json", files)
    print("Complete", job, time.ctime())


if __name__ == "__main__":
    main()
