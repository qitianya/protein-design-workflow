#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
motif.py

从原始 PDB 裁剪 motif 片段并生成 SALAD 所需的 REMARK 999 头部。
结构分段唯一来源：contig_after（var/motif 交替，始于 var，终于 var）。
AA 约束不在本脚本处理。
"""

import argparse
from pathlib import Path
from typing import List, Tuple, Optional

from Bio.PDB import PDBParser, PDBIO, Select

from contig_utils import (
    parse_contig_after,
    motif_res_ranges,
    compute_totals,
    check_total_len,
    MotifSeg,
    VarSeg,
)


# ========= REMARK 999 行构造 =========
def make_name_line(name: str) -> str:
    return f"REMARK 999 NAME   {name}\n"


def make_pdb_line(pdb_id: str) -> str:
    return f"REMARK 999 PDB    {pdb_id}\n"


def make_scaffold_line(min_len: int, max_len: int) -> str:
    if min_len < 0 or max_len < 0:
        raise ValueError(f"scaffold 段长度必须为非负整数，收到 ({min_len}, {max_len})")
    if min_len > max_len:
        raise ValueError(f"scaffold 段最小长度 {min_len} 大于最大长度 {max_len}")
    return f"REMARK 999 INPUT   {min_len:4d}{max_len:4d}\n"


def make_motif_line(chain: str, start: int, end: int, group: str = "A") -> str:
    if start > end:
        start, end = end, start
    return f"REMARK 999 INPUT  {chain}{start:4d}{end:4d} {group}\n"


def make_min_total_line(min_total: int) -> str:
    if min_total < 0:
        raise ValueError("MINIMUM TOTAL LENGTH 必须为非负整数")
    return f"REMARK 999 MINIMUM TOTAL LENGTH{min_total:7d}\n"


def make_max_total_line(max_total: int) -> str:
    if max_total < 0:
        raise ValueError("MAXIMUM TOTAL LENGTH 必须为非负整数")
    return f"REMARK 999 MAXIMUM TOTAL LENGTH{max_total:7d}\n"


# ========= PDB 选择器 =========
class MultiMotifSelect(Select):
    """
    保留指定链上、指定区间内的标准残基（ATOM）。
    motifs: List[MotifSeg]
    """

    def __init__(self, motifs: List[MotifSeg]):
        self.motif_map = {}
        for m in motifs:
            self.motif_map.setdefault(m.chain, []).append((m.start, m.end))

    def accept_chain(self, chain):
        return chain.id in self.motif_map

    def accept_residue(self, residue):
        if residue.id[0] != " ":
            return 0
        resseq = residue.id[1]
        ranges = self.motif_map.get(residue.get_parent().id, [])
        for start, end in ranges:
            if start <= resseq <= end:
                return 1
        return 0


def validate_motif_ranges(ori_pdb: Path, motifs: List[MotifSeg]):
    """确保 contig_after 中的每段 motif 在原始 PDB 中存在。"""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("ori", str(ori_pdb))
    model = next(struct.get_models())
    for m in motifs:
        if m.chain not in model:
            raise ValueError(f"contig_after motif 链 {m.chain} 不存在于 {ori_pdb}")
        chain = model[m.chain]
        resseqs = {r.id[1] for r in chain.get_residues() if r.id[0] == " "}
        if not any(start <= r <= end for r in resseqs for start, end in [(m.start, m.end)]):
            raise ValueError(f"contig_after motif {m.chain}{m.start}-{m.end} 在 {ori_pdb} 中找不到残基")


def build_motif_pdb(ori_pdb: Path, motifs: List[MotifSeg], out_pdb: Path) -> int:
    """裁剪 motif 段，写出 PDB，返回 motif 残基数。"""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("ori", str(ori_pdb))
    io = PDBIO()
    io.set_structure(struct)
    io.save(str(out_pdb), select=MultiMotifSelect(motifs))

    # 统计 motif 残基数
    count = 0
    model = next(struct.get_models())
    motif_map = {}
    for m in motifs:
        motif_map.setdefault(m.chain, []).append((m.start, m.end))
    for chain_id, ranges in motif_map.items():
        if chain_id not in model:
            continue
        chain = model[chain_id]
        for res in chain.get_residues():
            if res.id[0] != " ":
                continue
            resseq = res.id[1]
            for s, e in ranges:
                if s <= resseq <= e:
                    count += 1
                    break
    if count == 0:
        raise ValueError("motif_len=0，请检查 contig_after 中的 motif 区间是否存在对应残基")
    return count


def patch_remark_block(out_pdb: Path,
                       name: str,
                       pdb_id: str,
                       segments: List[VarSeg | MotifSeg],
                       min_total: int,
                       max_total: int):
    """在输出 PDB 前部插入 REMARK 999 块，保持其他行不变。"""
    with open(out_pdb, "r") as f:
        lines = f.readlines()

    head = []
    head.append(make_name_line(name))
    head.append(make_pdb_line(pdb_id))
    for seg in segments:
        if isinstance(seg, VarSeg):
            head.append(make_scaffold_line(seg.min_len, seg.max_len))
        else:
            head.append(make_motif_line(seg.chain, seg.start, seg.end, "A"))
    head.append(make_min_total_line(min_total))
    head.append(make_max_total_line(max_total))

    # 找到第一条非 REMARK 行插入
    insert_idx = 0
    for idx, line in enumerate(lines):
        if not line.startswith("REMARK"):
            insert_idx = idx
            break
    patched = lines[:insert_idx] + head + lines[insert_idx:]
    Path(out_pdb).write_text("".join(patched))


def main():
    ap = argparse.ArgumentParser(
        description="从原始 PDB 生成 SALAD 可用的 motif PDB（contig_after 为唯一结构分段定义）"
    )
    ap.add_argument("--pdb_id", required=True, help="PDB ID，例如 5WN9")
    ap.add_argument("--base_dir", default="data",
                    help="包含 oripdb/ 与 output/ 的根目录")
    ap.add_argument("--output_root", default=None, help="输出根目录（默认 base_dir/output）")
    ap.add_argument("--job_name", default=None, help="输出子目录名（默认 pdb_id）")
    ap.add_argument("--run_tag", default="default", help="输出文件名后缀")
    ap.add_argument("--pdb_chain", default="A",
                    help="原始 PDB 中 motif 所在链（若 contig_after motif 链缺失时用于提示）")
    ap.add_argument("--contig_after", required=True,
                    help="分段字符串：var/motif 交替，例如 '0-60;A37-51;30-60;A65-79;0-60'")
    ap.add_argument("--total_len", type=str, default=None,
                    help="目标总长度，可为单个整数或区间如 '180-220'（需位于可行区间）")
    ap.add_argument("--motif_name", default=None,
                    help="REMARK 999 NAME 字段，不填则用 ori_pdb 文件名 + '_MOTIF'")

    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    output_root = Path(args.output_root) if args.output_root else (base_dir / "output")
    job_name = args.job_name or args.pdb_id
    out_root = output_root / job_name
    out_root.mkdir(parents=True, exist_ok=True)
    motif_dir = out_root / "motif"
    motif_dir.mkdir(parents=True, exist_ok=True)

    ori_pdb = base_dir / "oripdb" / f"{args.pdb_id}.pdb"
    out_pdb = motif_dir / f"{args.pdb_id}_{args.run_tag}.pdb"

    segments = parse_contig_after(args.contig_after)
    motifs = [s for s in segments if isinstance(s, MotifSeg)]
    motif_ranges = motif_res_ranges(segments)

    # 合法性检查
    validate_motif_ranges(ori_pdb, motifs)
    motif_total, sum_var_min, sum_var_max, total_min, total_max = compute_totals(segments)
    def parse_total_len_arg(val: Optional[str]):
        if val is None:
            return None
        s = str(val).strip()
        if not s:
            return None
        if "-" in s:
            a, b = s.split("-", 1)
            a, b = int(a), int(b)
            if a > b:
                a, b = b, a
            return (a, b)
        return (int(s), int(s))

    total_len_req = parse_total_len_arg(args.total_len)
    min_total, max_total = check_total_len(total_len_req, total_min, total_max)

    motif_name = args.motif_name or (ori_pdb.stem + "_MOTIF")

    # 构建 motif PDB
    build_motif_pdb(ori_pdb, motifs, out_pdb)

    # 写 REMARK 999
    patch_remark_block(out_pdb, motif_name, args.pdb_id, segments, min_total, max_total)

    print(f"[INFO] contig_after = {args.contig_after}")
    print(f"[INFO] motif 段: {motif_ranges}")
    print(f"[INFO] 总长度范围: [{total_min}, {total_max}]，写入 MIN/MAX TOTAL = [{min_total}, {max_total}]")
    print(f"[OK] 写出 motif PDB: {out_pdb}")


if __name__ == "__main__":
    main()
