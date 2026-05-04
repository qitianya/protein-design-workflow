# Protein Design Workflow

This repository contains only the workflow code for:

1. motif extraction
2. SALAD backbone generation
3. ProteinMPNN sequence design
4. ESMFold refolding
5. evaluation

Large local data is intentionally excluded: input PDB datasets, generated outputs, model weights, SALAD checkpoints, ESMFold cache files, conda environments, and third-party repositories.

## Repository Layout

```text
run_workflow.py                 # CSV-driven entry point
scripts/
  driver.py                     # Runs the 5 workflow steps
  motif.py
  mpnn.py
  esm.py
  eva.py
  contig_utils.py
examples/
  workflow_input.example.csv
requirements.txt
.gitignore
```

## CSV Format

The input CSV should contain these columns:

```text
pdb_ids,pdb_chain,contig_after,fixed_aa,job_name,total_len
```

`contig_after` alternates variable linker segments and motif segments, for example:

```text
0-60;A37-51;30-60;A65-79;0-60
```

Put input structures outside git, for example:

```text
/path/to/pdbdataset/oripdb/<pdb_id>.pdb
```

## External Dependencies

Install or prepare these separately:

- SALAD code and a `.jax` checkpoint
- ProteinMPNN repository and weights
- ESMFold dependencies/cache
- Python environments suitable for each step

The workflow accepts separate Python executables for different conda environments.

## Example Run

```bash
python run_workflow.py \
  --csv examples/workflow_input.example.csv \
  --base_dir /path/to/pdbdataset \
  --output_root /path/to/output \
  --salad_script /path/to/salad/salad/training/eval_motif_benchmark_nocond.py \
  --salad_params /path/to/checkpoint-150000-ve.jax \
  --mpnn_repo /path/to/ProteinMPNN \
  --cache_dir /path/to/esmfold_v1_cache \
  --python_motif /path/to/salad_env/bin/python \
  --python_salad /path/to/salad_env/bin/python \
  --python_mpnn /path/to/salad_env/bin/python \
  --python_esm /path/to/esmfold_env/bin/python \
  --python_eva /path/to/eval_env/bin/python \
  --gpu 0
```

## GitHub Upload

From this directory:

```bash
git init
git add .
git status
git commit -m "Add protein design workflow"
git branch -M main
git remote add origin git@github.com:<USER>/<REPO>.git
git push -u origin main
```

