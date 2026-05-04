#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
SALAD + ProteinMPNN 联合脚本（基于 contig_after/fixed_aa）。

模式 1：--mode salad  (默认)
    使用 SALAD 输出（result_*.pdb + constrings.jsonl），
    contig_after 决定 motif 位置，fixed_aa 决定需要锁定的 AA 残基。

模式 2：--mode jsonl
    保留官方 ProteinMPNN jsonl 工作流。
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List

from contig_utils import parse_contig_after, MotifSeg


# ========== PDB 格式修复 ==========
def fix_pdb_format(pdb_path: Path):
    """
    将 SALAD 产出的 PDB 按标准列宽重写坐标列（30-54），避免 ProteinMPNN 解析失败。
    若无需修改则不动。
    """
    lines = []
    changed = False
    with pdb_path.open() as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
                parsed = False
                # 优先用固定列宽
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    parsed = True
                except ValueError:
                    pass
                # 退化：从行中提取最后 3 个浮点数
                if not parsed:
                    import re
                    floats = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", line)
                    if len(floats) >= 3:
                        try:
                            x, y, z = map(float, floats[-3:])
                            parsed = True
                        except Exception:
                            parsed = False
                if not parsed:
                    lines.append(line)
                    continue
                newline = f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"
                if newline != line:
                    changed = True
                lines.append(newline)
            else:
                lines.append(line)
    if changed:
        pdb_path.write_text("".join(lines))
        print(f"[INFO] 重新格式化 PDB 坐标列以供 ProteinMPNN: {pdb_path}")


# ========== 工具 ==========

def parse_fixed_aa_arg(s):
    """把 '170-176,188,189' 或 'A170-176'，支持分隔符逗号/分号 -> [170,...]；空/NaN/none -> []"""
    if s is None:
        return []
    s = str(s).strip()
    if not s or s.lower() in ["nan", "none", "null"]:
        return []
    s = s.replace(";", ",")
    res = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        # 去掉可选的链字母前缀
        if part and part[0].isalpha():
            part = part[1:].strip()
        if not part:
            # 只有链 ID，没有具体残基号，视为不固定
            print(f"[WARN] fixed_aa 项缺少残基号，已忽略。")
            continue
        if "-" in part:
            try:
                a, b = part.split("-", 1)
                a, b = int(a), int(b)
            except ValueError:
                print(f"[WARN] fixed_aa 区间无法解析，已跳过: '{part}'")
                continue
            step = 1 if a <= b else -1
            for r in range(a, b + step, step):
                res.append(r)
        else:
            try:
                res.append(int(part))
            except ValueError:
                print(f"[WARN] fixed_aa 残基号无法解析，已跳过: '{part}'")
                continue
    return sorted(set(res))


def flatten_motif_residues(motifs: List[MotifSeg]) -> List[int]:
    res = []
    for m in motifs:
        rng = range(m.start, m.end + 1) if m.start <= m.end else range(m.start, m.end - 1, -1)
        res.extend(list(rng))
    return res


def get_pdb_chain_length(pdb_path: Path, chain_id: str) -> int:
    """简易统计 PDB 中指定链的残基数（按 resSeq 去重）。"""
    residues = set()
    try:
        with pdb_path.open() as f:
            for line in f:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                if len(line) < 26:
                    continue
                if line[21].strip() != chain_id:
                    continue
                try:
                    resid = int(line[22:26])
                except ValueError:
                    continue
                residues.add(resid)
    except FileNotFoundError:
        return 0
    return len(residues)


def rename_constrings_chain(constrings_path: Path, target_chain: str):
    """如果唯一链不是 target_chain，自动改名为 target_chain。"""
    changed = False
    lines = []
    with constrings_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if target_chain not in obj and len(obj) == 1:
                only_chain = list(obj.keys())[0]
                obj[target_chain] = obj.pop(only_chain)
                changed = True
            lines.append(obj)
    if changed:
        with constrings_path.open("w") as f:
            for obj in lines:
                json.dump(obj, f)
                f.write("\n")
        print(f"[INFO] 已将 {constrings_path} 中唯一链重命名为 {target_chain}")
    return changed


def read_constrings(constrings_path: Path, chain_id: str):
    """读取 constrings.jsonl，返回 masks 列表和实际使用链 ID。"""
    masks = []
    used_chain = chain_id
    with constrings_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if chain_id not in obj:
                fallback = list(obj.keys())[0]
                print(f"[WARN] constrings 中不存在链 {chain_id}，自动使用链 {fallback}")
                used_chain = fallback
                masks.append(obj[fallback])
            else:
                masks.append(obj[chain_id])
    return masks, used_chain


def read_constrings_named(constrings_path: Path, chain_id: str):
    """读取 constrings_named.jsonl，返回 backbone->mask 映射和实际使用链 ID。"""
    mapping = {}
    used_chain = chain_id
    with constrings_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "backbone" not in obj:
                continue
            backbone = obj["backbone"]
            if chain_id in obj:
                mapping[backbone] = obj[chain_id]
            else:
                other_keys = [k for k in obj.keys() if k != "backbone"]
                if len(other_keys) == 1:
                    fallback = other_keys[0]
                    print(f"[WARN] constrings_named 中不存在链 {chain_id}，自动使用链 {fallback}")
                    used_chain = fallback
                    mapping[backbone] = obj[fallback]
                else:
                    print(f"[WARN] constrings_named 行缺少链 {chain_id} 且无唯一 fallback，已跳过 backbone={backbone}")
    return mapping, used_chain


def compute_fixed_positions_from_mask(mask: str,
                                      motif_res_list: List[int],
                                      fixed_res_list: List[int]):
    """
    利用 SALAD mask 中的 'F' 位置与 contig_after 中 motif 残基顺序一一对应，
    将 fixed_res_list 映射为 MPNN 需要的固定位置 (1-based)。
    """
    if not fixed_res_list:
        print("[INFO] fixed_res_list 为空：本次 MPNN 不锁定任何 AA。")
        return []
    f_idx = [i + 1 for i, ch in enumerate(mask) if ch == "F"]
    if len(f_idx) == 0:
        raise ValueError("mask 中没有 'F'，无法对应 motif。")
    if len(f_idx) != len(motif_res_list):
        print(f"[WARN] mask 中 F 的个数({len(f_idx)}) != motif 残基数({len(motif_res_list)})，按最小长度 zip。")
    resid_to_mpnn = {}
    for resid, idx in zip(motif_res_list, f_idx):
        resid_to_mpnn[resid] = idx
    fixed_positions = []
    seq_len = len(mask)
    for r in fixed_res_list:
        if r in resid_to_mpnn:
            pos = resid_to_mpnn[r]
            if pos > seq_len:
                print(f"[WARN] 固定位置 {pos} 超出当前序列长度 {seq_len}，已忽略。 (源残基 {r})")
                continue
            fixed_positions.append(pos)
        else:
            print(f"[WARN] fixed_aa 残基 {r} 不在 motif_res_list/F 中，将不会被锁定。")
    fixed_positions = sorted(set(fixed_positions))
    print(f"[INFO] 固定的 MPNN 位置 (1-based): {fixed_positions}")
    return fixed_positions

import os
import time
from typing import Optional, Sequence
def _write_jsonl(path: Path, obj: dict) -> None:
    """Write a single-line JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f)
        f.write("\n")


def _looks_like_sigsegv(e: subprocess.CalledProcessError) -> bool:
    """
    Heuristic: SIGSEGV may appear as returncode -11 (killed by signal),
    or 139 (128+11) depending on how the process was launched.
    Also check text in exception for 'SIGSEGV'.
    """
    rc = getattr(e, "returncode", None)
    if rc in (-11, 139):
        return True
    msg = str(e)
    return ("SIGSEGV" in msg) or ("Signals.SIGSEGV" in msg)


def mpnn_outputs_complete(out_folder: Path, min_fasta_records: int = 1) -> bool:
    if not Path(out_folder).exists():
        return False

    candidates = []
    for pat in ("seqs/*.fa*", "seqs/*.fasta*", "*.fa*", "*.fasta*"):
        candidates.extend(list(Path(out_folder).glob(pat)))
    candidates = [p for p in candidates if p.is_file() and p.stat().st_size > 0]
    if not candidates:
        return False

    def _count_records(p: Path) -> int:
        import gzip
        opener = gzip.open if p.name.endswith(".gz") else open
        n = 0
        with opener(p, "rt") as f:
            for line in f:
                if line.startswith(">"):
                    n += 1
        return n

    try:
        total = sum(_count_records(p) for p in candidates)
    except Exception:
        return False
    return total >= int(min_fasta_records)


def run_protein_mpnn_single(
    mpnn_repo: Path,
    pdb_path: Path,
    out_folder: Path,
    chain_id: str,
    fixed_positions,
    num_seq_per_target: int,
    omit_aas: str,
    model_name: str = "v_48_020",
    batch_size: int = 1,
    retry_gpu: int = 1,             # SIGSEGV 时 GPU 额外重试次数（1=总共跑2次）
    cpu_fallback: bool = True,      # GPU 失败后是否自动用 CPU 再跑一次
) -> None:
    """
    Run ProteinMPNN once for a single pdb backbone.

    - Writes fixed_positions.jsonl (if provided)
    - Writes chain_id.jsonl (always)
    - Passes stable env vars to reduce CUDA/torch random SIGSEGV
    - Retry once on SIGSEGV; then CPU fallback (optional)
    - Logs stdout/stderr to out_folder/mpnn_run.log
    """

    out_folder.mkdir(parents=True, exist_ok=True)
    pdb_name = pdb_path.stem

    # ---------- 1) fixed positions jsonl ----------
    fixed_json: Optional[Path] = out_folder / "fixed_positions.jsonl"
    if fixed_positions:
        # ensure int list
        fixed_positions = [int(x) for x in fixed_positions]
        # 保持你原本结构：{pdb_name: {chain_id: [pos...]}}
        _write_jsonl(fixed_json, {pdb_name: {chain_id: fixed_positions}})
        print(f"[INFO] 写出固定位置 jsonl: {fixed_json}")
    else:
        fixed_json = None

    # ---------- 2) chain_id jsonl (IMPORTANT: pass file path, not inline json) ----------
    chain_json = out_folder / "chain_id.jsonl"
    _write_jsonl(chain_json, {pdb_name: [chain_id]})

    # ---------- 3) env for child process ----------
    env = os.environ.copy()
    env.update({
        # 让 CUDA 错误更同步/更可控，降低“异步晚报->SIGSEGV”的概率
        "CUDA_LAUNCH_BLOCKING": "1",
        # 避免 addr2line 符号化卡住（只影响报错栈信息）
        "TORCH_DISABLE_ADDR2LINE": "1",
        "TORCH_SHOW_CPP_STACKTRACES": "1",

        # 线程限制：减少 MKL/OpenMP/BLAS 偶发冲突概率
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",

        # 可选：缓解 CUDA 内存碎片（对长批量跑常有帮助）
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128",
    })

    # ---------- 4) build cmd ----------
    cmd = [
        sys.executable,
        str(mpnn_repo / "protein_mpnn_run.py"),
        "--pdb_path", str(pdb_path),
        "--out_folder", str(out_folder),
        "--chain_id_jsonl", str(chain_json),
        "--num_seq_per_target", str(num_seq_per_target),
        "--omit_AAs", omit_aas,
        "--model_name", model_name,
        "--batch_size", str(batch_size),
    ]
    if fixed_json is not None:
        cmd += ["--fixed_positions_jsonl", str(fixed_json)]

    print("       " + " ".join(cmd))

    # ---------- 5) run with log ----------
    log_path = out_folder / "mpnn_run.log"

    def _run_once(run_env: dict, tag: str) -> None:
        with log_path.open("a") as lf:
            lf.write(f"\n\n===== RUN TAG: {tag} =====\n")
            lf.write("CMD: " + " ".join(cmd) + "\n")
            lf.flush()
            subprocess.run(
                cmd,
                check=True,
                env=run_env,
                stdout=lf,
                stderr=lf,
                text=True,
            )

    # ---------- 6) GPU attempts (with retry on SIGSEGV) ----------
    attempts_total = 1 + max(0, int(retry_gpu))
    for attempt in range(attempts_total):
        try:
            _run_once(env, tag=f"GPU attempt {attempt+1}/{attempts_total}")
            return
        except subprocess.CalledProcessError as e:
            if _looks_like_sigsegv(e) and attempt < attempts_total - 1:
                print(f"[WARN] ProteinMPNN SIGSEGV，等待 1s 后重试（{attempt+1}/{attempts_total-1}）...")
                time.sleep(1)
                continue

            # GPU 最终失败：尝试 CPU fallback
            if cpu_fallback:
                print("[WARN] GPU 运行失败，尝试 CPU 回退该 backbone ...")
                env_cpu = env.copy()
                env_cpu["CUDA_VISIBLE_DEVICES"] = ""   # 禁用 GPU
                # 有些机器还需要强制 torch 走 CPU，但通常 CUDA_VISIBLE_DEVICES="" 就够
                try:
                    _run_once(env_cpu, tag="CPU fallback")
                    return
                except subprocess.CalledProcessError:
                    # CPU 也失败：把原始异常抛出去
                    raise
            else:
                raise



# ========== 模式 1：SALAD ==========
def run_salad_mode(args):
    base_dir = Path(args.base_dir)
    output_root = Path(args.output_root) if args.output_root else (base_dir / "output")
    job_name = args.job_name or args.pdb_id
    out_root = output_root / job_name
    salad_dir = out_root / "salad"
    mpnn_dir = out_root / "mpnn"
    salad_dir.mkdir(parents=True, exist_ok=True)
    mpnn_dir.mkdir(parents=True, exist_ok=True)

    constr_named_path = salad_dir / "constrings_named.jsonl"
    constr_path = salad_dir / "constrings.jsonl"
    mpnn_repo = Path(args.mpnn_repo)

    segments = parse_contig_after(args.contig_after)
    motifs = [s for s in segments if isinstance(s, MotifSeg)]
    motif_res_list = flatten_motif_residues(motifs)
    fixed_res_list = parse_fixed_aa_arg(args.fixed_aa)

    print(f"[INFO] contig_after: {args.contig_after}")
    print(f"[INFO] motif 残基数: {len(motif_res_list)}，motif_res_list 前 10: {motif_res_list[:10]}")
    print(f"[INFO] 固定 AA 残基: {fixed_res_list}")

    pdb_files = sorted(salad_dir.glob("result_*_*.pdb"))

    if constr_named_path.exists():
        mask_map, used_chain = read_constrings_named(constr_named_path, args.chain_id)
        print(f"[INFO] 使用 constrings_named.jsonl，使用链: {used_chain}，掩码条数: {len(mask_map)}")
        for idx, pdb_path in enumerate(pdb_files):
            mask = mask_map.get(pdb_path.stem)
            if not mask:
                print(f"[WARN] backbone 缺少 constrings: {pdb_path.stem}，已跳过。")
                continue
            print(f"\n[INFO] ===== 设计第 {idx} 个 backbone: {pdb_path.name} =====")
            fix_pdb_format(pdb_path)
            fixed_positions = compute_fixed_positions_from_mask(mask, motif_res_list, fixed_res_list)
            chain_len = get_pdb_chain_length(pdb_path, used_chain)
            if chain_len and chain_len != len(mask):
                print(f"[WARN] constrings 长度 {len(mask)} 与 PDB 链 {used_chain} 长度 {chain_len} 不一致，固定位置将按 PDB 长度截断。")
            if chain_len and fixed_positions:
                filtered = [p for p in fixed_positions if p <= chain_len]
                if len(filtered) != len(fixed_positions):
                    dropped = sorted(set(fixed_positions) - set(filtered))
                    print(f"[WARN] 固定位置 {dropped} 超出 PDB 链 {used_chain} 长度 {chain_len}，已忽略。")
                fixed_positions = filtered
            out_folder = mpnn_dir / pdb_path.stem
            if args.skip_existing and (not args.force) and mpnn_outputs_complete(out_folder, min_fasta_records=args.num_seq_per_target):
                print(f"[INFO] 检测到已有输出，跳过该 backbone: {pdb_path.stem} -> {out_folder}")
                continue
            run_protein_mpnn_single(
                mpnn_repo=mpnn_repo,
                pdb_path=pdb_path,
                out_folder=out_folder,
                chain_id=used_chain,
                fixed_positions=fixed_positions,
                num_seq_per_target=args.num_seq_per_target,
                omit_aas=args.omit_aas,
                model_name=args.model_name,
                batch_size=args.batch_size,
            )
        return

    rename_constrings_chain(constr_path, args.chain_id)
    masks, used_chain = read_constrings(constr_path, args.chain_id)
    print(f"[INFO] 使用链: {used_chain}，掩码条数: {len(masks)}")

    if len(pdb_files) != len(masks):
        print(f"[WARN] PDB 数量({len(pdb_files)}) != constrings 行数({len(masks)})，按最小长度配对。")
    n = min(len(pdb_files), len(masks))

    for idx in range(n):
        pdb_path = pdb_files[idx]
        mask = masks[idx]
        print(f"\n[INFO] ===== 设计第 {idx} 个 backbone: {pdb_path.name} =====")
        fix_pdb_format(pdb_path)
        fixed_positions = compute_fixed_positions_from_mask(mask, motif_res_list, fixed_res_list)
        chain_len = get_pdb_chain_length(pdb_path, used_chain)
        if chain_len and chain_len != len(mask):
            print(f"[WARN] constrings 长度 {len(mask)} 与 PDB 链 {used_chain} 长度 {chain_len} 不一致，固定位置将按 PDB 长度截断。")
        if chain_len and fixed_positions:
            filtered = [p for p in fixed_positions if p <= chain_len]
            if len(filtered) != len(fixed_positions):
                dropped = sorted(set(fixed_positions) - set(filtered))
                print(f"[WARN] 固定位置 {dropped} 超出 PDB 链 {used_chain} 长度 {chain_len}，已忽略。")
            fixed_positions = filtered
        out_folder = mpnn_dir / pdb_path.stem
        run_protein_mpnn_single(
            mpnn_repo=mpnn_repo,
            pdb_path=pdb_path,
            out_folder=out_folder,
            chain_id=used_chain,
            fixed_positions=fixed_positions,
            num_seq_per_target=args.num_seq_per_target,
            omit_aas=args.omit_aas,
            model_name=args.model_name,
            batch_size=args.batch_size,
        )


# ========== 模式 2：jsonl ==========
def run_jsonl_mode(args):
    base_dir = Path(args.base_dir)
    output_root = Path(args.output_root) if args.output_root else (base_dir / "output")
    job_name = args.job_name or args.pdb_id
    out_root = output_root / job_name
    default_pdb_dir = out_root / "salad"
    default_jsonl_dir = out_root / "mpnn"
    mpnn_repo = Path(args.mpnn_repo)
    python = sys.executable
    pdb_dir = Path(args.pdb_dir) if args.pdb_dir else default_pdb_dir
    out_dir = Path(args.jsonl_out_dir) if args.jsonl_out_dir else default_jsonl_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    parsed_jsonl = out_dir / "parsed_pdbs.jsonl"
    assigned_jsonl = out_dir / "assigned_pdbs.jsonl"
    fixed_jsonl = out_dir / "fixed_pdbs.jsonl"

    # 1) parse_multiple_chains
    cmd_parse = [
        python,
        str(mpnn_repo / "helper_scripts" / "parse_multiple_chains.py"),
        "--input_path", str(pdb_dir),
        "--output_path", str(parsed_jsonl),
        "--chains_to_parse", args.chains_to_design,
    ]
    print(">> parse_multiple_chains.py:")
    print("   " + " ".join(cmd_parse))
    subprocess.run(cmd_parse, check=True)

    # 2) assign_fixed_chains
    cmd_assign = [
        python,
        str(mpnn_repo / "helper_scripts" / "assign_fixed_chains.py"),
        "--input_path", str(parsed_jsonl),
        "--output_path", str(assigned_jsonl),
        "--chains_to_keep", args.chains_to_design,
    ]
    print(">> assign_fixed_chains.py:")
    print("   " + " ".join(cmd_assign))
    subprocess.run(cmd_assign, check=True)

    # 3) 可选固定位置
    fixed_jsonl_to_use = assigned_jsonl
    if args.fixed_positions_per_chain:
        cmd_fixed = [
            python,
            str(mpnn_repo / "helper_scripts" / "make_fixed_positions_dict.py"),
            "--input_path", str(assigned_jsonl),
            "--output_path", str(fixed_jsonl),
            "--fixed_positions", args.fixed_positions_per_chain,
        ]
        print(">> make_fixed_positions_dict.py:")
        print("   " + " ".join(cmd_fixed))
        subprocess.run(cmd_fixed, check=True)
        fixed_jsonl_to_use = fixed_jsonl

    # 4) protein_mpnn_run.py --jsonl_path
    cmd_run = [
        python,
        str(mpnn_repo / "protein_mpnn_run.py"),
        "--jsonl_path", str(fixed_jsonl_to_use),
        "--out_folder", str(out_dir),
        "--num_seq_per_target", str(args.num_seq_per_target),
        "--omit_AAs", args.omit_aas,
        "--model_name", args.model_name,
        "--batch_size", str(args.batch_size),
    ]
    print(">> protein_mpnn_run.py:")
    print("   " + " ".join(cmd_run))
    subprocess.run(cmd_run, check=True)


# ========== 主入口 ==========
def main():
    ap = argparse.ArgumentParser(description="SALAD + ProteinMPNN 设计脚本（contig_after/fixed_aa 版本）")
    ap.add_argument("--pdb_id", required=True, help="PDB ID，例如 5WN9")
    ap.add_argument("--base_dir", default="data",
                    help="包含 oripdb/ 与 output/ 的根目录")
    ap.add_argument("--output_root", default=None, help="输出根目录（默认 base_dir/output）")
    ap.add_argument("--job_name", default=None, help="输出子目录名（默认 pdb_id）")
    ap.add_argument("--run_tag", default="default", help="保留参数（未在本脚本使用）")

    ap.add_argument("--mode", choices=["salad", "jsonl"], default="salad",
                    help="salad: SALAD 输出 + constrings；jsonl: 官方多样本工作流")

    # 通用参数
    ap.add_argument("--mpnn_repo", required=True, help="ProteinMPNN 仓库路径")
    ap.add_argument("--num_seq_per_target", type=int, default=10, help="每个目标设计的序列条数")
    ap.add_argument("--omit_aas", default="", help="禁止的氨基酸，如 'C' 或 'CP'")
    ap.add_argument("--model_name", default="v_48_020", help="ProteinMPNN 模型名")
    ap.add_argument("--batch_size", type=int, default=1, help="ProteinMPNN batch_size")
    ap.add_argument("--skip_existing", action="store_true",
                help="若检测到某个 backbone 的 out_folder 已存在 MPNN 输出（FASTA 记录数足够），则跳过该 backbone。")
    ap.add_argument("--force", action="store_true",
                help="强制重跑（即使已有输出）；优先级高于 --skip_existing。")
    # salad 模式
    ap.add_argument("--chain_id", default="A", help="SALAD/MPNN 使用的链 ID（通常 SALAD 输出为 A）")
    ap.add_argument("--contig_after", help="结构分段：var/motif 交替，例如 '0-60;A37-51;30-60;A65-79;0-60'")
    ap.add_argument("--fixed_aa", default="", help="需要固定的 PDB 残基号列表，如 '63-65,196-200'")

    # jsonl 模式
    ap.add_argument("--pdb_dir", help="jsonl 模式：要解析的一批 PDB 所在目录（默认 output/<job>/salad）")
    ap.add_argument("--jsonl_out_dir", help="jsonl 模式：输出目录（默认 output/<job>/mpnn）")
    ap.add_argument("--chains_to_design", default="A", help='jsonl 模式：要设计的链列表，如 "A" 或 "A C"')
    ap.add_argument("--fixed_positions_per_chain", default="",
                    help='jsonl 模式：每条链固定的位置，如 "1 2 3, 10 11 12"（同官方 README）')

    args = ap.parse_args()

    if args.mode == "salad":
        if not args.contig_after:
            ap.error("salad 模式需要 --contig_after")
        run_salad_mode(args)
    else:
        run_jsonl_mode(args)


if __name__ == "__main__":
    main()
