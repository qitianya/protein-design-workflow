#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
一键串联流水线：
motif.py -> SALAD (eval_motif_benchmark_nocond.py) -> mpnn.py -> esm.py -> eva.py
"""
import os
import argparse
import subprocess
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="串联运行 motif / SALAD / MPNN / ESMFold / EVA 全流程")
    p.add_argument("--pdb_ids", required=True,
                   help="用逗号分隔的 PDB ID 列表，如 '5WN9,6E6R'")
    p.add_argument("--base_dir", default="data",
                   help="包含 oripdb/ 与 output/ 的根目录")
    p.add_argument("--job_name", default=None,
                   help="输出子目录名（默认用 pdb_id）。自定义可避免不同任务互相覆盖，例如 5WN9_N_75。")
    p.add_argument("--run_tag", default="default",
                   help="用于区分同一 PDB 的批次，例如 motif_75")
    p.add_argument("--pdb_chain", default="A",
                   help="原始 oripdb 中的链 ID，motif 提取用")
    p.add_argument("--salad_chain", default="A",
                   help="SALAD/MPNN/EVA 所用链 ID（通常 SALAD 输出为 A）")
    p.add_argument("--output_root", default=None,
                   help="输出根目录（默认 base_dir/output）")

    # motif
    p.add_argument("--contig_after", required=True,
                   help="结构 motif + linker 规范字符串，例如 '0-60;A37-51;30-60;A65-79;0-60'")
    p.add_argument("--total_len", type=str, default=None, help="目标总长度，可为单个整数或区间如 '180-220'（需落在可行区间内）")

    # AA motif
    p.add_argument("--fixed_aa", default="",
                   help="需要固定氨基酸的 PDB 残基号列表，如 '170-176,188,189'，为空表示不固定")

    # SALAD
    p.add_argument("--config", required=True, help="SALAD 配置名，例如 default_vp")
    p.add_argument("--salad_params", required=True,
                   help="SALAD 参数文件路径，例如 /path/to/checkpoint.jax")
    p.add_argument("--salad_script", required=True,
                   help="SALAD eval_motif_benchmark_nocond.py 或兼容脚本路径")
    p.add_argument("--num_steps", type=int, default=100)
    p.add_argument("--out_steps", type=int, default=40)
    p.add_argument("--num_designs", type=int, default=10)
    p.add_argument("--prev_threshold", type=float, default=0.8)
    p.add_argument("--timescale_pos", default=None,
                   help="SALAD timescale_pos；默认随 config 自动选择 default_vp->cosine(t), default_ve_scaled->ve(t)")

    # MPNN
    p.add_argument("--mpnn_repo", required=True, help="ProteinMPNN 仓库路径")
    p.add_argument("--num_seq_per_target", type=int, default=10)
    p.add_argument("--omit_aas", default="", help="禁止的氨基酸，如 'C' 或 'CP'")

    # ESMFold
    p.add_argument("--cache_dir", required=True, help="ESMFold 模型缓存目录")
    p.add_argument("--max_seqs_per_backbone", type=int, default=None)
    # EVA
    p.add_argument("--motif_rmsd_mode", choices=["structure", "fixed", "both"], default="structure",
                   help="传递给 eva.py 的 motif RMSD 点集，默认 structure")

    # 各步骤可选 Python 解释器（用于切换不同 conda 环境）
    p.add_argument("--python_motif", default=None, help="运行 motif.py 的 python 可执行文件路径")
    p.add_argument("--python_salad", default=None, help="运行 SALAD 的 python 可执行文件路径")
    p.add_argument("--python_mpnn", default=None, help="运行 mpnn.py 的 python 可执行文件路径")
    p.add_argument("--python_esm", default=None, help="运行 esm.py 的 python 可执行文件路径（需 transformers 等依赖）")
    p.add_argument("--python_eva", default=None, help="运行 eva.py 的 python 可执行文件路径")
    p.add_argument(
        "--gpu",
        type=str,
        default="1",
        help="使用的 GPU 编号（传给下游 run_cmd 的 cuda 参数）"
    )
    return p.parse_args()


def run_cmd(cmd, cwd=None, cuda="1"):
    print(">>> 运行命令:", " ".join(cmd))
    env = os.environ.copy()
    if cuda is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda)
    subprocess.run(cmd, check=True, cwd=cwd, env=env)


def main():
    args = parse_args()
    pdb_ids = [p.strip() for p in args.pdb_ids.split(",") if p.strip()]

    for pdb_id in pdb_ids:
        prefix = f"[{pdb_id}]"
        base_dir = Path(args.base_dir)
        output_root = Path(args.output_root) if args.output_root else (base_dir / "output")
        job_name = args.job_name or pdb_id
        out_root = output_root / job_name
        motif_dir = out_root / "motif"
        salad_dir = out_root / "salad"
        mpnn_dir = out_root / "mpnn"
        esm_dir = out_root / "esm"
        eva_dir = out_root / "eva"

        # 确保输出目录存在
        for d in [motif_dir, salad_dir, mpnn_dir, esm_dir, eva_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # 步骤 1：motif.py
        print(f"{prefix} Step 1/5: 运行 motif.py ...")
        py_motif = args.python_motif or "python"
        motif_cmd = [
            py_motif, "motif.py",
            "--pdb_id", pdb_id,
            "--base_dir", str(base_dir),
            "--output_root", str(output_root),
            "--run_tag", args.run_tag,
            "--job_name", job_name,
            "--pdb_chain", args.pdb_chain,
            "--contig_after", args.contig_after,
        ]
        if args.total_len is not None:
            motif_cmd += ["--total_len", str(args.total_len)]
        run_cmd(motif_cmd, cwd=Path(__file__).parent, cuda=args.gpu)

        # 步骤 2：SALAD
        
        print(f"{prefix} Step 2/5: 运行 SALAD ...")
        py_salad = args.python_salad or "python"
        config = args.config
        params = args.salad_params 
        template = motif_dir / f"{pdb_id}_{args.run_tag}.pdb"
        timescale_pos = args.timescale_pos
        if timescale_pos is None:
            if "ve" in config:
                timescale_pos = "ve(t)"
            else:
                timescale_pos = "cosine(t)"

        salad_cmd = [
            py_salad, str(Path(args.salad_script).resolve()),
            "--config", config,
            "--params", params,
            "--template", str(template),
            "--out_path", str(salad_dir),
            "--num_steps", str(args.num_steps),
            "--out_steps", str(args.out_steps),
            "--prev_threshold", str(args.prev_threshold),
            "--num_designs", str(args.num_designs),
            "--timescale_pos", timescale_pos,
        ]
        run_cmd(salad_cmd, cuda=args.gpu)

        # 步骤 3：mpnn.py (SALAD 模式)
        print(f"{prefix} Step 3/5: 运行 mpnn.py ...")
        py_mpnn = args.python_mpnn or "python"
        mpnn_cmd = [
            py_mpnn, "mpnn.py",
            "--mode", "salad",
            "--pdb_id", pdb_id,
            "--base_dir", str(base_dir),
            "--output_root", str(output_root),
            "--job_name", job_name,
            "--run_tag", args.run_tag,
            "--mpnn_repo", args.mpnn_repo,
            "--chain_id", args.salad_chain,
            "--contig_after", args.contig_after,
            "--fixed_aa", args.fixed_aa,
            "--num_seq_per_target", str(args.num_seq_per_target),
        ]
        if args.omit_aas:
            mpnn_cmd += ["--omit_aas", args.omit_aas]
        run_cmd(mpnn_cmd, cwd=Path(__file__).parent, cuda=args.gpu)

        # 步骤 4：esm.py
        print(f"{prefix} Step 4/5: 运行 esm.py ...")
        py_esm = args.python_esm or "python"
        esm_cmd = [
            py_esm, "esm.py",
            "--pdb_id", pdb_id,
            "--base_dir", str(base_dir),
            "--output_root", str(output_root),
            "--job_name", job_name,
            "--run_tag", args.run_tag,
            "--cache_dir", args.cache_dir,
        ]
        if args.max_seqs_per_backbone is not None:
            esm_cmd += ["--max_seqs_per_backbone", str(args.max_seqs_per_backbone)]
        run_cmd(esm_cmd, cwd=Path(__file__).parent, cuda=args.gpu)

        # 步骤 5：eva.py
        print(f"{prefix} Step 5/5: 运行 eva.py ...")
        py_eva = args.python_eva or "python"
        eva_cmd = [
            py_eva, "eva.py",
            "--pdb_id", pdb_id,
            "--base_dir", str(base_dir),
            "--output_root", str(output_root),
            "--job_name", job_name,
            "--run_tag", args.run_tag,
            "--contig_after", args.contig_after,
            "--fixed_aa", args.fixed_aa,
            "--chain_id", args.salad_chain,
            "--motif_rmsd_mode", args.motif_rmsd_mode,
        ]
        run_cmd(eva_cmd, cwd=Path(__file__).parent, cuda=args.gpu)

        print(f"{prefix} ✅ 全流程完成，输出位于 {out_root}")


if __name__ == "__main__":
    main()
