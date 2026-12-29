"""Translate the seven archived ECD rules into chain-specific BioEmu2 inputs."""
from __future__ import annotations

import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import subprocess

from Bio import SeqIO

from compare_structures import reference_ca
from complex_interfaces import HOTSPOTS, _contacts, _read_atoms
from fk_2h62_reward import PartialComplexReward


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts/remote-runs"
STUDY = ROOT / "artifacts/analysis/ecd-scoring-study"
BMP6_FASTA = "4dbba9dd4f369037ba431095535a230ddc904754:examples/bmp90/BMP6_ACVR1_ACVR2B_deposited_native_no_tags.fasta"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sequences(fasta, expected_hash):
    if sha(fasta) != expected_hash:
        raise ValueError("FASTA differs from the sampling receipt")
    records = SeqIO.parse(StringIO(fasta.decode()), "fasta")
    return {record.id.split("|")[0]: str(record.seq) for record in records}


def panel_entry(target, job, rule, chains, distances, source_hashes):
    """Keep one bound per unique pair, including both receptor copies."""
    if set(chains) != set("ABCDEF") or any(chains[a] != chains[b] for a, b in ("AB", "CD", "EF")):
        raise ValueError(f"Unexpected 2:2:2 construct for {target}")
    pairs = []
    for (rec, i, lig, j), distance in sorted(distances.items()):
        # Follow BioEmu2's protein-protein example, rounded upward in half Å steps.
        bound = math.ceil(2 * (distance + 1.0)) / 2
        if rec not in "CDEF" or lig not in "AB" or not 4 <= bound <= 20:
            raise ValueError(f"Invalid {target} interface or distance")
        pairs.append(dict(receptor=rec, i=i, ligand=lig, j=j, ca_angstrom=distance,
                          max_distance=bound))
    if {pair["receptor"] for pair in pairs} != set("CDEF"):
        raise ValueError(f"Incomplete receptor coverage for {target}")
    return dict(target=target, source_job=job, rule=rule, chains=chains, pairs=pairs,
                source_sha256=source_hashes)


def mapped_entry(job, source_job):
    folder = RUNS / str(job)
    spec_path = folder / ("reward-spec.json" if job == 58134290 else "parent_spec.json")
    spec = json.loads(spec_path.read_text())
    if job == 58139638:
        fasta = subprocess.check_output(["git", "show", BMP6_FASTA], cwd=ROOT)
    else:
        fasta = (folder / ("source.fasta" if job == 58134290 else "fasta.fasta")).read_bytes()
    chains = sequences(fasta, spec["fasta_sha256"])
    for row in spec["chains"]:
        if sha(chains[row["input_chain"]].encode()) != row["sequence_sha256"]:
            raise ValueError(f"Chain mismatch in {spec_path}")
    distances = {}
    for row in spec["pairs"]:
        left, right = row["left"], row["right"]
        if left["chain"] in "AB":
            left, right = right, left
        for atom in (left, right):
            sequence = chains[atom["chain"]]
            if atom["atom"] != "CA" or sequence[atom["position"] - 1] != atom["residue"]:
                raise ValueError(f"Unexpected endpoint {atom}")
        pair = left["chain"], left["position"], right["chain"], right["position"]
        if distances.setdefault(pair, row["distance_angstrom"]) != row["distance_angstrom"]:
            raise ValueError(f"Conflicting targets for {pair}")
    hashes = {"fasta": sha(fasta), "rule": sha(spec_path.read_bytes())}
    return panel_entry(spec["target_id"], source_job, spec["recipe_id"], chains, distances, hashes)


def bmp2_entry(partial):
    """Use only experimentally observed hotspot contacts and the original packing motifs."""
    if partial:
        job = 58030762
        target = "BMP2_BMPR1A_ACVR2B"
        reference = ROOT / "artifacts/structures/2h62-inpaint/prepared/observed"
        fasta_path = ROOT / "examples/2h62-inpaint-bmpr1a-trimmed.fasta"
    else:
        job = 57994908
        target = "BMP2_BMPR1A_ACVR2A"
        reference = ROOT / "artifacts/analysis/2goo_assembly_audit/derived/A_half_symmetry/reference"
        fasta_path = ROOT / "examples/2goo_hexamer.fasta"
    receipt = json.loads((RUNS / str(job) / "fk-experiment.json").read_text())
    cif, pdb = reference.with_suffix(".cif"), reference.with_suffix(".pdb")
    hashes = {"fasta": receipt["fasta_sha256"]}
    for path in (cif, pdb):
        key = "reference_" + path.suffix[1:]
        hashes[key] = sha(path.read_bytes())
        if hashes[key] != receipt[key + "_sha256"]:
            raise ValueError(f"Reference mismatch for {target}")
    original = sequences(fasta_path.read_bytes(), hashes["fasta"])
    # Normalize input and output order to ligand A/B, type I C/D, type II E/F.
    naming = dict(zip("ADBECF", "ABCDEF"))
    chains = {naming[c]: seq for c, seq in original.items()}
    refs = {c: reference_ca(cif, c) for c in ("ABCD" if partial else "ABCDEF")}
    atoms = _read_atoms(pdb, refs)
    offset = 0
    if partial:
        start, stop = receipt["config"]["reward"]["prediction_sequence_spans"]["BMPR1A"]
        if original["B"] != refs["B"].full_sequence[start:stop]:
            raise ValueError("BMPR1A trim mismatch")
        offset = start
    for chain, ref in refs.items():
        if chain != "B" or not partial:
            if original[chain] != ref.full_sequence:
                raise ValueError(f"Sequence mismatch for {chain}")

    distances = {}
    for rec in ("BC" if partial else "BCEF"):
        if partial and rec == "C":
            motifs = PartialComplexReward(cif, pdb).motifs
            pairs = {(pos, row["ligand_chain"], row["ligand_position"])
                     for name, pos in (("W60_packing", 59), ("Y42_engagement", 41))
                     for row in motifs[name]}
            pairs.add((60, "A", 87))  # L61–S88, as a residue proximity cue only
        else:
            ref = refs[rec]
            hotspots = HOTSPOTS["BMPR1A" if rec in "BE" else "ACVR2A"]
            indices = set()
            for author, expected in hotspots:
                index = ref.full_positions[ref.author_residues.index(author)]
                if ref.full_sequence[index] != expected:
                    raise ValueError(f"Hotspot mismatch for {rec}{author}")
                indices.add(index)
            pairs = {p for p in _contacts(atoms, rec, ("A", "D")) if p[0] in indices}
        for i, lig, j in pairs:
            distance = math.dist(atoms[rec, i, "CA"], atoms[lig, j, "CA"])
            position = i + 1 - (offset if rec == "B" else 0)
            distances[naming[rec], position, naming[lig], j+1] = distance
            if partial:
                # The opposite 2H62 site is inferred only by swapping ligand copies.
                mate = {"B": "D", "C": "F"}[rec]
                opposite = {"A": "B", "D": "A"}[lig]
                distances[mate, position, opposite, j+1] = distance
    rule = "2H62 observed hotspots, packing and L61 with swapped copies" if partial else "2GOO hotspots"
    return panel_entry(target, job, rule, chains, distances, hashes)


if __name__ == "__main__":
    panel = [bmp2_entry(True), bmp2_entry(False)]
    for job, source in [(58139638, 58107636), (58134290, 58134290), (58197170, 58139988),
                        (58197169, 58185779), (58228478, 58209925)]:
        panel.append(mapped_entry(job, source))
    data = (json.dumps(panel, indent=2, sort_keys=True) + "\n").encode()
    STUDY.mkdir(parents=True, exist_ok=True)
    dest = STUDY / f"bioemu2-{sha(data)[:16]}.json"
    dest.write_bytes(data)
    print(dest, sha(data))
    for idx, row in enumerate(panel):
        print(idx, row["target"], sum(map(len, row["chains"].values())), len(row["pairs"]))
