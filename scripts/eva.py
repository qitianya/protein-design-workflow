#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
综合评估脚本（contig_after / fixed_aa 版本）
路径约定：
    base_dir/output/<job_name>/
        motif/<pdb_id>_<run_tag>.pdb
        salad/
        esm/esmfold_summary.csv
        eva/<pdb_id>_<run_tag>_design_eval_all.csv
结构分段唯一来源：contig_after；AA 约束唯一来源：fixed_aa。
motif RMSD 点集：
    structure motif：contig_after 中 MotifSeg 展开的所有残基（默认行为）。
    fixed-aa motif：固定氨基酸集合（通常 17 个核心残基，必须能映射到结构 motif）。
通过 --motif_rmsd_mode 切换：structure / fixed / both。both 时 sc_rmsd_motif 取 structure
（保持兼容），并额外输出 *_struct / *_fixed 列。对 motif RMSD 强制长度一致；若映射或
长度异常，返回 NaN 并在 sc_motif_status/detail 中说明。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer

from contig_utils import parse_contig_after, MotifSeg

parser = PDBParser(QUIET=True)

AA3_TO_AA1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E",
    "PHE": "F", "GLY": "G", "HIS": "H", "ILE": "I",
    "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N",
    "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S",
    "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


# ========= 基础工具 =========
def parse_fixed_aa_arg(s):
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
        if part and part[0].isalpha():  # 允许带链字母
            part = part[1:]
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            step = 1 if a <= b else -1
            for r in range(a, b + step, step):
                res.append(r)
        else:
            res.append(int(part))
    return sorted(set(res))


def flatten_motif_positions(motifs: list[MotifSeg]):
    """按 contig_after 顺序展开 motif 残基 (chain, resseq)。"""
    out = []
    for m in motifs:
        rng = range(m.start, m.end + 1) if m.start <= m.end else range(m.start, m.end - 1, -1)
        for r in rng:
            out.append((m.chain, r))
    return out


def _constrings_is_named(constrings_path: Path):
    """检查 jsonl 是否包含 backbone 字段。"""
    if not constrings_path.exists():
        return False
    with constrings_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            return "backbone" in obj
    return False


def load_constrings_named(constrings_path: Path, chain_id="A"):
    """读取带 backbone 字段的 constrings.jsonl，返回 backbone->mask 映射。"""
    result = {}
    with constrings_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "backbone" not in obj:
                continue
            stem = obj["backbone"]
            if chain_id in obj:
                mask = obj[chain_id]
            else:
                other_keys = [k for k in obj.keys() if k != "backbone"]
                if len(other_keys) == 1:
                    fallback = other_keys[0]
                    print(f"[WARN] constrings {constrings_path} 中不存在链 {chain_id}，使用链 {fallback}")
                    mask = obj[fallback]
                else:
                    print(f"[WARN] 行缺少链 {chain_id} 且无唯一 fallback，已跳过 backbone={stem}")
                    continue
            result[stem] = mask
    return result


def load_constrings_legacy(constrings_path: Path, chain_id="A"):
    """旧版：按行号与 result_*.pdb 排序绑定。"""
    def rename_if_needed():
        changed = False
        new_objs = []
        with constrings_path.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if chain_id not in obj and len(obj) == 1:
                    only_chain = list(obj.keys())[0]
                    obj[chain_id] = obj.pop(only_chain)
                    changed = True
                new_objs.append(obj)
        if changed:
            with constrings_path.open("w") as f:
                for obj in new_objs:
                    json.dump(obj, f)
                    f.write("\n")
            print(f"[INFO] 已将 {constrings_path} 中唯一链重命名为 {chain_id}")

    rename_if_needed()
    index_to_mask = {}
    with constrings_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if chain_id not in obj:
                fallback = list(obj.keys())[0]
                print(f"[WARN] constrings 中不存在链 {chain_id}，自动使用链 {fallback}")
                index_to_mask[len(index_to_mask)] = obj[fallback]
            else:
                index_to_mask[len(index_to_mask)] = obj[chain_id]
    pdb_files = sorted(constrings_path.parent.glob("result_*_*.pdb"))
    result = {}
    for idx, pdb_path in enumerate(pdb_files):
        if idx in index_to_mask:
            result[pdb_path.stem] = index_to_mask[idx]
    print(f"[WARN] constrings.jsonl 无 backbone 字段，使用按索引绑定（不安全）。mask 行数={len(index_to_mask)}，PDB 数={len(pdb_files)}，按字典序对齐 result_*_*.pdb。")
    return result


def load_constrings(constrings_path: Path, chain_id="A"):
    """读取 constrings.jsonl（优先带 backbone 版本），返回 (backbone->mask 映射, used_named:bool)。"""
    if not constrings_path.exists():
        print(f"[WARN] 未找到 constrings 文件: {constrings_path}")
        return {}, False
    if _constrings_is_named(constrings_path):
        return load_constrings_named(constrings_path, chain_id=chain_id), True
    return load_constrings_legacy(constrings_path, chain_id=chain_id), False


def get_chain(structure, chain_id="A"):
    model = next(structure.get_models())
    try:
        return model[chain_id]
    except KeyError:
        return next(model.get_chains())


def get_ca_list(chain):
    ca_atoms = []
    for res in chain:
        hetflag, resseq, icode = res.id
        if hetflag != " ":
            continue
        if "CA" in res:
            ca_atoms.append(res["CA"])
    return ca_atoms


def chain_res_ca_map(structure):
    model = next(structure.get_models())
    mp = {}
    for chain in model:
        for res in chain:
            hetflag, resseq, icode = res.id
            if hetflag != " " or "CA" not in res:
                continue
            mp[(chain.id, resseq)] = res["CA"]
    return mp


def superimpose_rmsd(ca_ref, ca_mobile):
    min_len = min(len(ca_ref), len(ca_mobile))
    if min_len < 3:
        return None
    sup = Superimposer()
    sup.set_atoms(ca_ref[:min_len], ca_mobile[:min_len])
    return float(sup.rms)


def superimpose_rmsd_strict(ca_ref, ca_mobile):
    """
    Kabsch RMSD，要求点数一致且 >=3；否则返回 None。
    用于 motif RMSD，禁止静默截断。
    """
    if len(ca_ref) != len(ca_mobile) or len(ca_ref) < 3:
        return None
    sup = Superimposer()
    sup.set_atoms(ca_ref, ca_mobile)
    return float(sup.rms)


def seq_identity(seq1, seq2):
    min_len = min(len(seq1), len(seq2))
    if min_len == 0:
        return 0.0
    same = sum(1 for a, b in zip(seq1[:min_len], seq2[:min_len]) if a == b)
    return same / min_len


def compute_diversity_metrics(df):
    diversity = {}
    for backbone, group in df.groupby("backbone"):
        seqs = list(group["sequence"])
        ids = list(group["design_id"])
        n = len(seqs)
        if n <= 1:
            for did in ids:
                diversity[did] = (np.nan, np.nan)
            continue
        id_mat = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                id_val = seq_identity(seqs[i], seqs[j])
                id_mat[i, j] = id_mat[j, i] = id_val
        for i, did in enumerate(ids):
            others = np.delete(id_mat[i], i)
            diversity[did] = (float(others.max()), float(others.mean()))
    return diversity


def mean_plddt_from_pdb(pdb_path: Path):
    vals = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                try:
                    b = float(line[60:66])
                    vals.append(b)
                except ValueError:
                    continue
    if not vals:
        return np.nan
    return float(np.mean(vals) / 100.0)


def compute_fixed_positions_from_mask(mask: str,
                                      motif_pos_list: list[tuple],
                                      fixed_res_list: list[int]):
    """
    使用 mask 中的 F 顺序对应 motif_pos_list 顺序，得到固定的 MPNN index (1-based)。
    """
    if not fixed_res_list:
        return {}
    f_idx = [i + 1 for i, ch in enumerate(mask) if ch == "F"]
    if len(f_idx) == 0:
        return {}
    mapping = {}
    for (chain, resid), idx in zip(motif_pos_list, f_idx):
        mapping[resid] = idx  # resid 为原始 PDB 残基号
    return mapping


# ========= 主流程 =========
def main():
    ap = argparse.ArgumentParser(
        description="综合评估 SALAD + ProteinMPNN + ESMFold 设计结果（contig_after/fixed_aa）"
    )
    ap.add_argument("--pdb_id", required=True, help="PDB ID，例如 5WN9")
    ap.add_argument("--base_dir", default="data",
                    help="包含 oripdb/ 与 output/ 的根目录")
    ap.add_argument("--output_root", default=None, help="输出根目录（默认 base_dir/output）")
    ap.add_argument("--job_name", default=None, help="输出子目录名（默认 pdb_id）")
    ap.add_argument("--run_tag", default="default", help="区分批次")
    ap.add_argument("--contig_after", required=True,
                    help="结构分段字符串，例如 '0-60;A37-51;30-60;A65-79;0-60'")
    ap.add_argument("--fixed_aa", default="", help="需要固定的 PDB 残基号，如 '63-65,196-200'")
    ap.add_argument("--chain_id", default="A", help="SALAD/ESM/EVA 所用链 ID")
    ap.add_argument(
        "--motif_rmsd_mode",
        choices=["structure", "fixed", "both"],
        default="structure",
        help="motif RMSD 点集来源：structure(默认)/fixed/both",
    )

    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    output_root = Path(args.output_root) if args.output_root else (base_dir / "output")
    job_name = args.job_name or args.pdb_id
    run_tag = args.run_tag
    chain_id = args.chain_id

    out_root = output_root / job_name
    motif_dir = out_root / "motif"
    salad_pdb_dir = out_root / "salad"
    esm_dir = out_root / "esm"
    eva_dir = out_root / "eva"
    eva_dir.mkdir(parents=True, exist_ok=True)

    design_csv = esm_dir / "esmfold_summary.csv"
    # 优先使用带 backbone 名的 constrings_named.jsonl；否则退回旧版 constrings.jsonl
    constrings_path = salad_pdb_dir / "constrings_named.jsonl"
    if not constrings_path.exists():
        constrings_path = salad_pdb_dir / "constrings.jsonl"
    motif_pdb = motif_dir / f"{args.pdb_id}_{run_tag}.pdb"
    out_csv = eva_dir / f"{args.pdb_id}_{run_tag}_design_eval_all.csv"

    segments = parse_contig_after(args.contig_after)
    motifs = [s for s in segments if isinstance(s, MotifSeg)]
    motif_pos_list = flatten_motif_positions(motifs)
    fixed_res_list = parse_fixed_aa_arg(args.fixed_aa)
    print(f"[INFO] contig_after: {args.contig_after}")
    print(f"[INFO] motif 残基数: {len(motif_pos_list)}，fixed_aa: {fixed_res_list}")

    df = pd.read_csv(design_csv)
    print(f"[INFO] 从 {design_csv} 读到 {len(df)} 条设计。")
    for col in ["backbone", "design_id", "sequence", "esmfold_pdb"]:
        if col not in df.columns:
            raise ValueError(f"设计 CSV 中缺少必要列: {col}")

    pdb_files = {p.stem: p for p in salad_pdb_dir.glob("*.pdb") if p.is_file()}
    backbone_to_mask, constrings_named = load_constrings(constrings_path, chain_id=chain_id)

    # motif 参考 CA (按 motif_pos_list 顺序)
    s_motif = parser.get_structure("motif", str(motif_pdb))
    ca_map = chain_res_ca_map(s_motif)
    motif_ref_ca = [ca_map[pos] for pos in motif_pos_list if pos in ca_map]
    ref_missing = len(motif_pos_list) - len(motif_ref_ca)
    motif_ref_ca_map = {pos: ca_map[pos] for pos in motif_pos_list if pos in ca_map}

    results = []
    for idx, row in df.iterrows():
        backbone = str(row["backbone"])
        design_id = str(row["design_id"])
        seq = str(row["sequence"])
        esm_pdb = Path(row["esmfold_pdb"])

        salad_pdb = pdb_files.get(backbone, None)
        mask = backbone_to_mask.get(backbone, None)

        sc_all = None
        sc_motif = None
        sc_motif_struct = None
        sc_motif_fixed = None
        status_struct = None
        status_fixed = None
        detail_struct = None
        detail_fixed = None
        plddt_mean = mean_plddt_from_pdb(esm_pdb) if esm_pdb.is_file() else np.nan

        s_salad = parser.get_structure("salad", str(salad_pdb)) if salad_pdb and salad_pdb.is_file() else None
        s_esm = parser.get_structure("esm", str(esm_pdb)) if esm_pdb.is_file() else None
        ca_esm_all = get_ca_list(get_chain(s_esm, chain_id)) if s_esm else None

        # 全链 RMSD
        if s_salad is not None and s_esm is not None:
            ca_salad = get_ca_list(get_chain(s_salad, chain_id))
            sc_all = superimpose_rmsd(ca_salad, ca_esm_all or [])

        # motif RMSD（严格映射，无长度截断）
        def prepare_mapping():
            if mask is None:
                if constrings_named:
                    return None, "MASK_MISSING", f"backbone={backbone} 不在 constrings"
                return None, "NO_MASK", "constrings 缺少对应 mask"
            if ca_esm_all is None:
                return None, "NO_ESM_PDB", "缺少 ESMFold 结构"
            if len(mask) != len(ca_esm_all):
                return None, "MASK_BACKBONE_MISMATCH", f"mask_len={len(mask)},ca_len={len(ca_esm_all)}"
            f_positions = [i + 1 for i, ch in enumerate(mask) if ch == "F"]
            if len(f_positions) != len(motif_pos_list):
                return None, "MAPPING_MISMATCH", f"F_count={len(f_positions)},motif_len={len(motif_pos_list)}"
            return {motif_pos_list[i]: f_positions[i] for i in range(len(motif_pos_list))}, "OK", f"F_count={len(f_positions)}"

        mapping, mapping_status, mapping_detail = prepare_mapping()

        # structure motif
        if args.motif_rmsd_mode in ["structure", "both"]:
            if ref_missing > 0:
                status_struct = "MISSING_CA"
                detail_struct = f"ref_missing={ref_missing}"
            elif mapping_status != "OK":
                status_struct = mapping_status
                detail_struct = mapping_detail
            else:
                esm_ca_struct = []
                for pos in motif_pos_list:
                    idx0 = mapping[pos] - 1
                    if 0 <= idx0 < len(ca_esm_all):
                        esm_ca_struct.append(ca_esm_all[idx0])
                if len(esm_ca_struct) != len(motif_ref_ca):
                    status_struct = "LEN_MISMATCH"
                    detail_struct = f"ref_len={len(motif_ref_ca)},esm_len={len(esm_ca_struct)}"
                else:
                    sc_motif_struct = superimpose_rmsd_strict(motif_ref_ca, esm_ca_struct)
                    status_struct = "OK" if sc_motif_struct is not None else "LEN_MISMATCH"
                    detail_struct = f"ref_len={len(motif_ref_ca)},esm_len={len(esm_ca_struct)}"

        # fixed-aa motif
        if args.motif_rmsd_mode in ["fixed", "both"]:
            if not fixed_res_list:
                status_fixed = "NO_FIXED"
                detail_fixed = "fixed_res_list 为空"
            elif ref_missing > 0:
                status_fixed = "MISSING_CA"
                detail_fixed = f"ref_missing={ref_missing}"
            elif mapping_status != "OK":
                status_fixed = mapping_status
                detail_fixed = mapping_detail
            else:
                fixed_positions = [pos for pos in motif_pos_list if pos[1] in fixed_res_list]
                if not fixed_positions:
                    status_fixed = "NO_FIXED"
                    detail_fixed = "fixed_res_list 未落在 motif 上"
                else:
                    ref_fixed = []
                    esm_fixed = []
                    for pos in fixed_positions:
                        ref_ca = motif_ref_ca_map.get(pos, None)
                        idx0 = mapping.get(pos, 0) - 1
                        esm_ca = ca_esm_all[idx0] if 0 <= idx0 < len(ca_esm_all) else None
                        if ref_ca is not None and esm_ca is not None:
                            ref_fixed.append(ref_ca)
                            esm_fixed.append(esm_ca)
                    if len(ref_fixed) != len(fixed_positions) or len(esm_fixed) != len(fixed_positions):
                        status_fixed = "MISSING_CA"
                        detail_fixed = f"fixed_expected={len(fixed_positions)},ref_fixed={len(ref_fixed)},esm_fixed={len(esm_fixed)}"
                    else:
                        sc_motif_fixed = superimpose_rmsd_strict(ref_fixed, esm_fixed)
                        status_fixed = "OK" if sc_motif_fixed is not None else "LEN_MISMATCH"
                        detail_fixed = f"fixed_len={len(ref_fixed)}"

        # 兼容旧列输出
        if args.motif_rmsd_mode == "structure":
            sc_motif = sc_motif_struct
            status_main = status_struct
            detail_main = detail_struct
        elif args.motif_rmsd_mode == "fixed":
            sc_motif = sc_motif_fixed
            status_main = status_fixed
            detail_main = detail_fixed
        else:  # both
            sc_motif = sc_motif_struct
            status_main = status_struct
            detail_main = detail_struct

        # 固定位点检查
        violation = None
        checked = None
        seq_len_mismatch = None
        fixed_ok = None
        if mask is not None and fixed_res_list:
            mapping = compute_fixed_positions_from_mask(mask, motif_pos_list, fixed_res_list)
            fixed_positions = [mapping[r] for r in fixed_res_list if r in mapping]
            if fixed_positions:
                s_salad = parser.get_structure("salad", str(salad_pdb)) if salad_pdb else None
                salad_seq = ""
                if s_salad:
                    seq_chars = []
                    for res in get_chain(s_salad, chain_id):
                        if res.id[0] != " ":
                            continue
                        resname = res.get_resname().upper()
                        seq_chars.append(AA3_TO_AA1.get(resname, "X"))
                    salad_seq = "".join(seq_chars)
                violation = 0
                checked = 0
                seq_len_mismatch = (len(seq) != len(salad_seq))
                for pos in fixed_positions:
                    idx0 = pos - 1
                    if idx0 < len(seq) and idx0 < len(salad_seq):
                        checked += 1
                        if seq[idx0] != salad_seq[idx0]:
                            violation += 1
                fixed_ok = (violation == 0)

        row_out = {
            "design_id": design_id,
            "backbone": backbone,
            "sequence": seq,
            "esmfold_pdb": str(esm_pdb),
            "sc_rmsd_all": sc_all,
            "sc_rmsd_motif": sc_motif,
            "sc_motif_status": status_main,
            "sc_motif_detail": detail_main,
            "plddt_mean": plddt_mean,
            "fixed_violation_count": violation,
            "fixed_checked_positions": checked,
            "fixed_ok": fixed_ok,
            "fixed_seq_len_mismatch": seq_len_mismatch,
            "seq_len": len(seq),
        }
        if args.motif_rmsd_mode == "both":
            row_out["sc_rmsd_motif_struct"] = sc_motif_struct
            row_out["sc_rmsd_motif_fixed"] = sc_motif_fixed
            row_out["sc_motif_status_struct"] = status_struct
            row_out["sc_motif_status_fixed"] = status_fixed
            row_out["sc_motif_detail_struct"] = detail_struct
            row_out["sc_motif_detail_fixed"] = detail_fixed

        for col in [
            "mean_plddt", "min_plddt", "max_plddt",
            "mpnn_header", "mpnn_score", "mpnn_global_score",
            "mpnn_seq_recovery", "temperature", "sample",
            "score", "seq_recovery", "header",
        ]:
            if col in df.columns:
                row_out[col] = row.get(col, np.nan)

        results.append(row_out)

    out_df = pd.DataFrame(results)

    diversity = compute_diversity_metrics(out_df)
    out_df["closest_identity"] = out_df["design_id"].map(lambda x: diversity.get(x, (np.nan, np.nan))[0])
    out_df["mean_identity"] = out_df["design_id"].map(lambda x: diversity.get(x, (np.nan, np.nan))[1])

    out_df.to_csv(out_csv, index=False)
    print("✅ 评估结果写入:", out_csv)


if __name__ == "__main__":
    main()
