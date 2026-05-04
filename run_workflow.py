#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
CSV-driven protein design workflow:
motif extraction -> SALAD -> ProteinMPNN -> ESMFold -> evaluation.

This entry point intentionally keeps machine-specific paths configurable.
Large external repositories, model weights, input PDBs, and outputs should not be
committed to this repository.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DRIVER = REPO_ROOT / "scripts" / "driver.py"


def normalize_str(val):
    if pd.isna(val):
        return ""
    return str(val).strip()


def clean_contig_after(contig_str: str) -> str:
    """Remove straight/curly quotes around contig strings copied from spreadsheets."""
    if not contig_str:
        raise ValueError("contig_after is empty; please check the CSV input")

    cleaned = contig_str.replace("“", "").replace("”", "").replace('"', "").replace("'", "").strip()
    if not cleaned:
        raise ValueError(f"contig_after value {contig_str!r} became empty after cleaning")
    return cleaned


def parse_args():
    parser = argparse.ArgumentParser(description="Run the motif/SALAD/MPNN/ESMFold/EVA workflow from a CSV file.")

    parser.add_argument("--csv", default=str(REPO_ROOT / "examples" / "workflow_input.example.csv"),
                        help="Input CSV with columns: pdb_ids,pdb_chain,contig_after,fixed_aa,job_name,total_len")
    parser.add_argument("--driver", default=str(DEFAULT_DRIVER), help="Path to scripts/driver.py")
    parser.add_argument("--base_dir", required=True,
                        help="Dataset root containing oripdb/<pdb_id>.pdb. Outputs default to base_dir/output.")
    parser.add_argument("--output_root", default=None, help="Output root directory. Default: <base_dir>/output")

    parser.add_argument("--run_tag", default="motif_75")
    parser.add_argument("--config", default="default_ve_scaled")
    parser.add_argument("--salad_params", required=True, help="Path to SALAD .jax parameter file")
    parser.add_argument("--salad_script", required=True,
                        help="Path to SALAD eval_motif_benchmark_nocond.py or compatible script")
    parser.add_argument("--mpnn_repo", required=True, help="Path to local ProteinMPNN repository")
    parser.add_argument("--cache_dir", required=True, help="ESMFold torch hub/model cache directory")

    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--out_steps", type=int, default=400)
    parser.add_argument("--num_designs", type=int, default=700)
    parser.add_argument("--prev_threshold", type=float, default=0.99)
    parser.add_argument("--timescale_pos", default="ve(t)")
    parser.add_argument("--num_seq_per_target", type=int, default=8)
    parser.add_argument("--omit_aas", default="C")
    parser.add_argument("--max_seqs_per_backbone", type=int, default=8)
    parser.add_argument("--motif_rmsd_mode", choices=["structure", "fixed", "both"], default="both")
    parser.add_argument("--salad_chain", default="A")

    parser.add_argument("--python_motif", default=sys.executable)
    parser.add_argument("--python_salad", default=sys.executable)
    parser.add_argument("--python_mpnn", default=sys.executable)
    parser.add_argument("--python_esm", default=sys.executable)
    parser.add_argument("--python_eva", default=sys.executable)

    parser.add_argument("--run_from", type=int, default=None, help="1-based first CSV row to run")
    parser.add_argument("--run_to", type=int, default=None, help="1-based last CSV row to run")
    parser.add_argument("--gpu", default="0", help="GPU id, for CUDA_VISIBLE_DEVICES")

    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.csv)
    print("Total rows:", len(df))
    print("Columns:", df.columns.tolist())

    if "#" in df.columns:
        df = df.rename(columns={"#": "idx"})

    driver = Path(args.driver).resolve()
    for i, row in df.iterrows():
        row_num = i + 1
        if args.run_from is not None and row_num < args.run_from:
            continue
        if args.run_to is not None and row_num > args.run_to:
            break

        pdb_id = normalize_str(row.get("pdb_ids"))
        pdb_chain = normalize_str(row.get("pdb_chain", "A")) or "A"
        contig_after = clean_contig_after(normalize_str(row.get("contig_after")))
        fixed_aa = normalize_str(row.get("fixed_aa"))
        job_name = normalize_str(row.get("job_name")) or pdb_id

        total_len = None
        total_len_raw = row.get("total_len", None)
        if pd.notna(total_len_raw):
            total_len = str(total_len_raw).strip() or None

        print(f"\n=== [row {row_num}/{len(df)}] {pdb_id} ({job_name}) ===")
        print(f"contig_after: {contig_after}")

        cmd = [
            args.python_motif,
            str(driver),
            "--pdb_ids", pdb_id,
            "--base_dir", args.base_dir,
            "--job_name", job_name,
            "--run_tag", args.run_tag,
            "--pdb_chain", pdb_chain,
            "--salad_chain", args.salad_chain,
            "--contig_after", contig_after,
            "--config", args.config,
            "--salad_params", args.salad_params,
            "--salad_script", args.salad_script,
            "--num_steps", str(args.num_steps),
            "--out_steps", str(args.out_steps),
            "--num_designs", str(args.num_designs),
            "--prev_threshold", str(args.prev_threshold),
            "--timescale_pos", args.timescale_pos,
            "--num_seq_per_target", str(args.num_seq_per_target),
            "--omit_aas", args.omit_aas,
            "--cache_dir", args.cache_dir,
            "--max_seqs_per_backbone", str(args.max_seqs_per_backbone),
            "--mpnn_repo", args.mpnn_repo,
            "--motif_rmsd_mode", args.motif_rmsd_mode,
            "--python_motif", args.python_motif,
            "--python_salad", args.python_salad,
            "--python_mpnn", args.python_mpnn,
            "--python_esm", args.python_esm,
            "--python_eva", args.python_eva,
            "--fixed_aa", fixed_aa,
            "--gpu", args.gpu,
        ]

        if total_len is not None:
            cmd += ["--total_len", str(total_len)]
        if args.output_root:
            cmd += ["--output_root", args.output_root]

        print(">> Command:")
        print("   " + " ".join(cmd))

        result = subprocess.run(
            cmd,
            cwd=driver.parent,
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)} if args.gpu is not None else None,
        )

        print("=== STDOUT ===")
        print(result.stdout)
        print("=== STDERR ===")
        print(result.stderr)

        if result.returncode != 0:
            raise RuntimeError(f"Workflow failed at row {row_num}, returncode={result.returncode}")

    print("\nAll selected rows finished.")


if __name__ == "__main__":
    main()
