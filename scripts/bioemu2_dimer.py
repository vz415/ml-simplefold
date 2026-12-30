"""Soft ligand contacts for the ECD experiments, in construct numbering."""
from __future__ import annotations

import math

# Task order and inputs are pinned by PANEL_SHA in run_bioemu2_ecd.py.
# Distances (Å) measured from A/B in the corresponding pre-numbered references
# under artifacts/analysis/ecd-scoring-study/bioemu2-comparison. Each pair has
# a heavy-atom contact within 5 Å. BMP4 uses aligned BMP2 sites (+2 in this region).
# Columns: original job, reference, Cys, Asn, Tyr, CA distances C-C, N-Y, Y-N.
SITES = {
    "BMP2_BMPR1A_ACVR2B": (61020960, "2H62", 78, 59, 103, 6.789803, 7.917129, 7.491675),
    "BMP2_BMPR1A_ACVR2A": (61020975, "2GOO", 78, 59, 103, 7.069785, 7.509519, 7.509125),
    "BMP6_ACVR1_ACVR2B": (61020978, "9N4K", 103, 83, 128, 6.046314, 7.772429, 7.838728),
    "BMP4_BMPR1A_ACVR2B": (61022902, "2H62", 80, 61, 105, 6.789803, 7.917129, 7.491675),
    "BMP7_BMPR1A_ACVR2A": (61022903, "1LX5", 103, 83, 128, 6.107248, 8.043991, 8.043991),
    "BMP7_ACVR1_ACVR2A": (61023175, "1LX5", 103, 83, 128, 6.107248, 8.043991, 8.043991),
}


def add_dimer(entry):
    """Leave the original receptor pairs intact, including their evaluation denominator."""
    job, source, c, n, y, cc, ny, yn = SITES[entry["target"]]
    for chain in "AB":
        if "".join(entry["chains"][chain][i-1] for i in (c, n, y)) != "CNY":
            raise ValueError("Ligand numbering differs from the contact table")

    # Use one ceiling for both off-center contacts so swapping A and B has no effect.
    pairs = [dict(i=i, j=j, ca_angstrom=distance, max_distance=math.ceil(2*(limit+1))/2)
             for i, j, distance, limit in ((c, c, cc, cc), (n, y, ny, max(ny, yn)),
                                           (y, n, yn, max(ny, yn)))]
    return dict(entry, previous_job=job, dimer_reference=source,
                homolog_transfer=entry["target"].startswith("BMP4_"), dimer_pairs=pairs)


def dimer_report(coords, pairs):
    """Use the same distances on saved controls and new samples. Coordinates in Å."""
    distances = [math.dist(coords["A", p["i"], "CA"], coords["B", p["j"], "CA"]) for p in pairs]
    c = pairs[0]["i"]
    return dict(distances_A=distances,
                met=sum(d <= p["max_distance"] for d, p in zip(distances, pairs)),
                sulfur_distance_A=math.dist(coords["A", c, "SG"], coords["B", c, "SG"]))


# Intrachain cystine pairs identified by SG distances in the same references as
# SITES. Columns are i, j and the larger of the two measured CA distances (Å).
# 2H62 positions transfer to BMP4 with an offset of two. No bonds are declared.
FOLD_SITES = {
    "2H62": ((14, 79, 5.435589), (43, 111, 5.859136), (47, 113, 5.992590)),
    "2GOO": ((14, 79, 5.464956), (43, 111, 5.830065), (47, 113, 6.167571)),
    "9N4K": ((38, 104, 5.392789), (67, 136, 5.831725), (71, 138, 6.443999)),
    "1LX5": ((38, 104, 5.574912), (67, 136, 5.761378), (71, 138, 6.181677)),
}


def add_fold(entry):
    """Extend the dimer condition with three long-range contacts per ligand."""
    offset = 2 if entry["homolog_transfer"] else 0
    pairs = []
    for chain in "AB":
        sequence = entry["chains"][chain]
        for start, end, distance in FOLD_SITES[entry["dimer_reference"]]:
            i, j = start + offset, end + offset
            if sequence[i-1] != "C" or sequence[j-1] != "C":
                raise ValueError(f"Unexpected ligand position in {chain} {i}-{j}")
            pairs.append(dict(chain=chain, i=i, j=j, ca_angstrom=distance,
                              max_distance=math.ceil(2*(distance+1))/2))
    return dict(entry, fold_pairs=pairs)


def fold_report(coords, pairs):
    """Report Cα limit satisfaction separately from sulfur separation."""
    def distances(atom):
        return [math.dist(coords[p["chain"], p["i"], atom], coords[p["chain"], p["j"], atom])
                for p in pairs]

    ca = distances("CA")
    return dict(distances_A=ca, sulfur_distances_A=distances("SG"),
                met=sum(d <= p["max_distance"] for d, p in zip(ca, pairs)))
