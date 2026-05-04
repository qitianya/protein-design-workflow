#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ESMFold 评估脚本（适配 SALAD + ProteinMPNN 新流程）

功能：
1. 遍历 mpnn_out_dir 下的每个 backbone 子目录（如 result_0_40/）。
2. 读取子目录里的 seqs/*.fa（ProteinMPNN 默认输出的 FASTA）。
3. 跳过 native 序列，只对 header 中包含 "sample=" 的设计序列做折叠。
4. 用 Meta 官方 esm 库的 ESMFold 折叠每条序列，写出 PDB。
5. 生成一个 esmfold_summary.csv，记录：
   - backbone
   - design_id
   - sequence
   - mpnn_header
   - mpnn_score / global_score / seq_recovery / T / sample
   - esmfold_pdb
   - mean_plddt / min_plddt / max_plddt

特别说明：
- 脚本名是 esm.py，会与官方 esm 包同名，直接 `import esm` 会导入本文件导致死循环。
  因此下方通过临时修改 sys.path + importlib 显式导入 site-packages 中的官方 esm，并绑定为 meta_esm。
- 最小自测（可选 `--self_test`）：`python esm.py --self_test --cache_dir /path/to/cache`
"""

import argparse
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch


@contextmanager
def _import_meta_esm():
    """
    临时移除当前脚本所在目录，防止 `import esm` 导入本文件自身。
    返回官方 esm 包模块。
    """
    import importlib
    this_dir = Path(__file__).resolve().parent
    orig_path = list(sys.path)
    sys.path = [p for p in orig_path if Path(p).resolve() != this_dir]
    try:
        yield importlib.import_module("esm")
    finally:
        sys.path = orig_path


def mean_plddt_from_pdb(pdb_path: Path):
    vals = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                try:
                    vals.append(float(line[60:66]))
                except Exception:
                    continue
    if not vals:
        return np.nan, np.nan, np.nan
    arr = np.asarray(vals, dtype=float)
    return float(arr.mean()), float(arr.min()), float(arr.max())


# ========== ESMFold 封装 ==========

def load_esmfold(cache_dir: Path, device: torch.device, chunk_size: int):
    """加载官方 esmfold_v1 模型，只调用一次。"""
    print(f"[INFO] 加载 ESMFold 模型（cache_dir={cache_dir}）...")
    import torch.hub
    torch.hub.set_dir(str(cache_dir))
    with _import_meta_esm() as meta_esm:
        model = meta_esm.pretrained.esmfold_v1()
    model = model.eval().to(device)
    if chunk_size:
        model.set_chunk_size(chunk_size)
    return model


@torch.no_grad()
def fold_one(sequence: str,
             out_pdb: Path,
             model,
             device: torch.device):
    """
    用官方 ESMFold 折叠一条氨基酸序列，并把结构写到 out_pdb。
    返回 (mean_plddt, min_plddt, max_plddt)。
    """
    pdb_str = model.infer_pdb(sequence)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    with out_pdb.open("w") as f:
        f.write(pdb_str)
    mean_plddt, min_plddt, max_plddt = mean_plddt_from_pdb(out_pdb)
    print(f"    ↳ ESMFold done, PDB → {out_pdb.name}, mean pLDDT={mean_plddt:.1f}")
    return mean_plddt, min_plddt, max_plddt


# ========== 解析 ProteinMPNN FASTA ==========

def parse_fasta(fasta_path: Path):
    """
    解析 FASTA 文件，返回 list[(header, seq)]。
    header 不带 '>'。
    """
    records = []
    header = None
    seq_lines = []

    with fasta_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                # 收尾前一条
                if header is not None:
                    records.append((header, "".join(seq_lines)))
                header = line[1:]
                seq_lines = []
            else:
                seq_lines.append(line)

    if header is not None:
        records.append((header, "".join(seq_lines)))

    return records


def parse_mpnn_header(header: str):
    """
    粗略从 ProteinMPNN 的 FASTA header 中解析出：
    - score
    - global_score
    - seq_recovery
    - temperature (T)
    - sample
    都可能不存在，因此用 dict 返回，缺失的键不会出现。
    """
    info = {"mpnn_header": header}

    def _extract_float(pattern):
        m = re.search(pattern, header)
        return float(m.group(1)) if m else None

    def _extract_int(pattern):
        m = re.search(pattern, header)
        return int(m.group(1)) if m else None

    # 例：score=-3.1234
    s = _extract_float(r"score=([-\d\.eE]+)")
    if s is not None:
        info["mpnn_score"] = s

    gs = _extract_float(r"global_score=([-\d\.eE]+)")
    if gs is not None:
        info["mpnn_global_score"] = gs

    sr = _extract_float(r"seq_recovery=([-\d\.eE]+)")
    if sr is not None:
        info["mpnn_seq_recovery"] = sr

    T = _extract_float(r"T=([0-9\.]+)")
    if T is not None:
        info["temperature"] = T

    sample = _extract_int(r"sample=(\d+)")
    if sample is not None:
        info["sample"] = sample

    return info


# ========== 主逻辑 ==========

def main():

    parser = argparse.ArgumentParser(
        description="用 ESMFold 对 ProteinMPNN 设计序列做结构预测（适配 SALAD→MPNN 输出结构）"
    )
    parser.add_argument(
        "--pdb_id",
        required=True,
        help="PDB ID，例如 5WN9（用于自动拼接输入/输出路径）",
    )
    parser.add_argument(
        "--base_dir",
        default="data",
        help="包含 oripdb/ 与 output/ 的根目录，默认 data",
    )
    parser.add_argument(
        "--output_root",
        default=None,
        help="输出根目录（默认 base_dir/output）",
    )
    parser.add_argument(
        "--job_name",
        default=None,
        help="输出子目录名（默认用 pdb_id），便于区分同一 PDB 的不同任务。",
    )
    parser.add_argument(
        "--run_tag",
        default="default",
        help="用于区分同一 PDB 的不同设计批次（拼进日志文件名等用途），默认 default",
    )
    parser.add_argument(
        "--cache_dir",
        required=True,
        help="ESMFold 模型缓存目录（和你旧脚本里的 CACHE_DIR 一样）"
    )
    parser.add_argument(
        "--max_seqs_per_backbone",
        type=int,
        default=None,
        help="每个 backbone 最多折叠多少条设计序列（None 表示全部）"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="设备，如 'cuda' 或 'cpu'；默认自动检测"
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=None,
        help="ESMFold 分块大小，默认 None（使用模型默认值）"
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="若目标 PDB 已存在则跳过推理，直接解析现有 PDB 的 pLDDT"
    )
    parser.add_argument(
        "--self_test",
        action="store_true",
        help="仅跑一条短序列做自测，不进入批处理（默认关闭）"
    )
    parser.add_argument("--shard_id", type=int, default=0, help="第几个分片，从 0 开始")
    parser.add_argument("--num_shards", type=int, default=1, help="总分片数，例如 2 表示用两张 GPU 并行")

    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    output_root = Path(args.output_root) if args.output_root else (base_dir / "output")
    pdb_id = args.pdb_id
    job_name = args.job_name or pdb_id

    out_root = output_root / job_name
    mpnn_out_dir = out_root / "mpnn"
    esm_out_root = out_root / "esm"
    cache_dir = Path(args.cache_dir)

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("[INFO] Using device:", device)

    esm_out_root.mkdir(parents=True, exist_ok=True)

    # 1. 加载 ESMFold
    model = load_esmfold(cache_dir, device, chunk_size=args.chunk_size)

    if args.self_test:
        test_seq = "ACDEFGHIKLMNPQRSTVWY"
        out_pdb = esm_out_root / "self_test.pdb"
        print("[INFO] 运行 self_test，仅折叠一条短序列。")
        fold_one(test_seq, out_pdb, model=model, device=device)
        print(f"[INFO] self_test 完成，PDB: {out_pdb}")
        return

    # 2. 遍历 mpnn_out_dir 下的子目录（每个子目录对应一个 backbone，如 result_0_40）
    all_backbone_dirs = sorted([p for p in mpnn_out_dir.iterdir() if p.is_dir()])
    print(f"[INFO] 在 {mpnn_out_dir} 下发现 {len(all_backbone_dirs)} 个 backbone 子目录。")

    # 分片：不同进程处理不同 backbone
    if args.num_shards > 1:
        all_backbone_dirs = all_backbone_dirs[args.shard_id::args.num_shards]
        print(f"[INFO] shard {args.shard_id}/{args.num_shards}: 分到 {len(all_backbone_dirs)} 个 backbones")

    summary_records = []

    for b_idx, backbone_dir in enumerate(all_backbone_dirs, start=1):
        backbone_name = backbone_dir.name  # 例如 result_0_40
        seqs_dir = backbone_dir / "seqs"
        if not seqs_dir.exists():
            print(f"[WARN] backbone={backbone_name} 下找不到 seqs/ 目录，跳过。")
            continue

        fasta_files = sorted([p for p in seqs_dir.glob("*.fa*") if p.is_file()])
        if not fasta_files:
            print(f"[WARN] backbone={backbone_name} 的 seqs/ 里没有 FASTA 文件，跳过。")
            continue

        print(f"\n[INFO] ({b_idx}/{len(all_backbone_dirs)}) 处理 backbone: {backbone_name}")
        # 理论上通常就一个 fasta，比如 result_0_40.fa；这里做成循环更通用
        design_counter = 0

        for fasta_path in fasta_files:
            print(f"  [FASTA] {fasta_path.name}")
            records = parse_fasta(fasta_path)

            for header, seq in records:
                # ProteinMPNN 的第一条往往是 native：header 里没有 sample= 字样；
                # 我们只对真正的设计（带 sample=）做 ESMFold。
                if "sample=" not in header:
                    print(f"    跳过（看起来是 native）：{header[:80]}")
                    continue

                design_counter += 1
                if args.max_seqs_per_backbone is not None and \
                        design_counter > args.max_seqs_per_backbone:
                    print(f"    已达到 max_seqs_per_backbone={args.max_seqs_per_backbone}，后续序列跳过。")
                    break

                info = parse_mpnn_header(header)

                # design_id：尽量包含 backbone + sample 信息，便于追踪
                sample_id = info.get("sample", design_counter)
                T = info.get("temperature", None)
                if T is not None:
                    design_id = f"{backbone_name}_T{T}_sample{sample_id}"
                else:
                    design_id = f"{backbone_name}_sample{sample_id}"

                print(f"    [{design_counter}] Folding design_id={design_id}, len={len(seq)}")

                # 输出 PDB 路径：esm_out_root/backbone_name/design_id_esmfold.pdb
                esm_backbone_dir = esm_out_root / backbone_name
                out_pdb = esm_backbone_dir / f"{design_id}_esmfold.pdb"

                if args.skip_existing and out_pdb.exists():
                    print(f"    ↳ 已存在，跳过推理，解析现有 PDB: {out_pdb.name}")
                    mean_plddt, min_plddt, max_plddt = mean_plddt_from_pdb(out_pdb)
                else:
                    mean_plddt, min_plddt, max_plddt = fold_one(
                        sequence=seq,
                        out_pdb=out_pdb,
                        model=model,
                        device=device,
                    )

                record = {
                    "backbone": backbone_name,
                    "design_id": design_id,
                    "sequence": seq,
                    "esmfold_pdb": str(out_pdb),
                    "mean_plddt": mean_plddt,
                    "min_plddt": min_plddt,
                    "max_plddt": max_plddt,
                }
                record.update(info)  # 合并 mpnn_score / global_score / seq_recovery 等
                summary_records.append(record)

    # 3. 写出 summary CSV
    if summary_records:
        summary_df = pd.DataFrame(summary_records)
        if args.num_shards > 1:
            summary_csv = esm_out_root / f"esmfold_summary_shard{args.shard_id}of{args.num_shards}.csv"
        else:
            summary_csv = esm_out_root / "esmfold_summary.csv"
        summary_df.to_csv(summary_csv, index=False)
        print(f"\n[INFO] 共折叠 {len(summary_records)} 条设计序列。")
        print(f"[INFO] ESMFold 结果映射已写出：{summary_csv}")
    else:
        print("\n[WARN] 没有任何设计序列被折叠，请检查 mpnn_out_dir 和 FASTA 格式。")


if __name__ == "__main__":
    main()
