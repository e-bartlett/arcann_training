#!/usr/bin/env python3
"""CPU (symmetrix) setup for a MACE LAMMPS exploration (non-he path).

The GPU explore job runs model 0 through ML-IAP (``pair_style mliap unified``,
Kokkos/CUDA). On CPU nodes the explore job runs a LAMMPS built with
``pair_symmetrix`` (https://github.com/wcwitt/symmetrix) instead, which
evaluates MACE from a spline/JSON form of the model. This script, copied into
each trajectory folder by ``exploration prepare`` when the exploration machine
keyword has ``arch_type: "cpu"``, does the two things that needs:

1. Converts every committee ``.model`` to ``<out-dir>/<name>.symmetrix.json``
   with ``symmetrix_extract_mace``, keeping only the elements named on the
   ``pair_coeff * * <elements>`` line of the LAMMPS input. ``--out-dir`` is
   shared by all trajectories of the iteration: the first job converts (about
   a minute per model) under an exclusive lock, the others wait and reuse the
   files. Each JSON is written under a temporary name and renamed, so a killed
   job never leaves a partial file. A JSON made with another ``--r-min`` or
   other elements is remade.
2. Writes ``--write-in``: the LAMMPS input with
       pair_style mliap unified <model 0> 0
       pair_coeff * * O H
   replaced by
       pair_style symmetrix/mace
       pair_coeff * * <out-dir>/<model 0>.symmetrix.json O H
   and, if the input has no ``atom_modify map`` (pair_symmetrix needs an atom
   map), ``atom_modify map array`` before the box is created. Everything else
   (fixes, dumps, ``run``) is unchanged, so one ``<system>.in`` in
   ``user_files/`` serves both GPU and CPU explorations.

``--r-min`` (default 0.5 A, symmetrix's default) is where the radial splines
start: LAMMPS stops with "Out of bounds in MACE" on any pair of atoms closer
than that. Lower it if your system has legitimately shorter contacts.

Runs in the CPU symmetrix environment (symmetrix + mace-torch + torch).

Usage:
    python mace_symmetrix_prep.py --lammps-in X.in --write-in X.symmetrix.in \
        --out-dir ../../../symmetrix_models --models a.model b.model c.model
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from mace_model_devi import read_pair_coeff_elements


def json_name(model: Path) -> str:
    """mace_1_008.model (or .model-mliap_lammps.pt) -> mace_1_008.symmetrix.json"""
    name = model.name.removesuffix("-mliap_lammps.pt").removesuffix(".model")
    return f"{name}.symmetrix.json"


def extract_command():
    """symmetrix_extract_mace from this Python's environment, else from PATH."""
    candidate = Path(sys.executable).parent / "symmetrix_extract_mace"
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("symmetrix_extract_mace")
    if found is None:
        sys.exit("symmetrix_extract_mace not found: is the symmetrix environment active?")
    return found


def is_current(path: Path, r_min: float, atomic_numbers) -> bool:
    """True if path is a JSON made with this r_min for these elements."""
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        data.get("radial_spline_r_min") == r_min
        and sorted(data.get("atomic_numbers", [])) == sorted(atomic_numbers)
    )


def convert_models(models, out_dir: Path, elements, r_min: float, spline_points: int):
    from ase.data import atomic_numbers as ase_numbers

    wanted = sorted({ase_numbers[e] for e in elements})
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for model in models:
            out = out_dir / json_name(model)
            if is_current(out, r_min, wanted):
                print(f"{out} up to date", flush=True)
                continue
            if out.is_file():
                print(f"{out}: made with another r_min or other elements, remaking", flush=True)
            tmp = out.with_name(f"{out.name}.tmp{os.getpid()}")
            cmd = [
                extract_command(), "-m", str(model.resolve()),
                "-s", *sorted(set(elements)),
                "--r-min", str(r_min),
                "--num-spline-points", str(spline_points),
                "-o", str(tmp),
            ]
            print("+", " ".join(cmd), flush=True)
            try:
                subprocess.run(cmd, check=True)
                os.replace(tmp, out)
            finally:
                tmp.unlink(missing_ok=True)
            print(f"wrote {out}", flush=True)


def symmetrix_input(lammps_in: Path, model0_json: Path, pair_style: str):
    """The LAMMPS input lines with the ML-IAP pair style swapped for pair_symmetrix."""
    out = []
    n_style = n_coeff = 0
    lines = lammps_in.read_text().splitlines()
    has_map = any(
        (t := l.split("#", 1)[0].split())[:1] == ["atom_modify"] and "map" in t for l in lines
    )
    for line in lines:
        tokens = line.split("#", 1)[0].split()
        if not has_map and tokens[:1] in (["read_data"], ["read_restart"], ["create_box"]):
            out.append("atom_modify map array  # pair_symmetrix needs an atom map")
            has_map = True
        if tokens[:1] == ["pair_style"]:
            if tokens[1:2] != ["mliap"]:
                sys.exit(
                    f"{lammps_in}: expected 'pair_style mliap unified ...', found '{line.strip()}'. "
                    "Only a single MACE ML-IAP pair style can be converted for CPU."
                )
            line = f"pair_style {pair_style}"
            n_style += 1
        elif tokens[:1] == ["pair_coeff"]:
            if tokens[1:3] != ["*", "*"] or len(tokens) < 4:
                sys.exit(f"{lammps_in}: expected 'pair_coeff * * <elements>', found '{line.strip()}'.")
            line = f"pair_coeff * * {model0_json} {' '.join(tokens[3:])}"
            n_coeff += 1
        out.append(line)
    if n_style != 1 or n_coeff != 1:
        sys.exit(f"{lammps_in}: need exactly one pair_style and one pair_coeff line "
                 f"(found {n_style} and {n_coeff}).")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lammps-in", required=True, type=Path)
    parser.add_argument("--write-in", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--models", required=True, nargs="+", type=Path,
                        help="committee, model 0 (the one LAMMPS propagates) first")
    parser.add_argument("--r-min", type=float, default=0.5,
                        help="radial spline start in A (default: 0.5)")
    parser.add_argument("--num-spline-points", type=int, default=1024)
    parser.add_argument("--float32", action="store_true",
                        help="run LAMMPS with pair_style symmetrix/mace/float32")
    args = parser.parse_args(argv)

    models = [Path(str(m).removesuffix("-mliap_lammps.pt")) for m in args.models]
    missing = [str(m) for m in models if not m.exists()]
    if missing:
        sys.exit(f"Model files not found: {' '.join(missing)}")

    elements = read_pair_coeff_elements(args.lammps_in)
    convert_models(models, args.out_dir, elements, args.r_min, args.num_spline_points)

    model0_json = (args.out_dir / json_name(models[0])).resolve()
    pair_style = "symmetrix/mace/float32" if args.float32 else "symmetrix/mace"
    lines = symmetrix_input(args.lammps_in, model0_json, pair_style)
    args.write_in.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.write_in} ({pair_style}, model 0: {model0_json.name}, elements {' '.join(elements)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
