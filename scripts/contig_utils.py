#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared utilities for parsing `contig_after` (structural segmentation) and handling
motif/linker lengths across the pipeline.

Segment grammar (always alternating var/motif starting and ending with var):
    var0 ; motif1 ; var1 ; motif2 ; ... ; motif_k ; var_k

- var:  "X-Y" (non-negative integers), gives allowed length range [X, Y].
- motif: "CHAINstart-end" (chain letter + residue indices, inclusive).

Helpers provided:
    parse_contig_after(s): list of segments with kind, ranges, and derived metrics.
    motif_res_ranges(segments): list[(chain, start, end)].
    linker_ranges(segments): list[(min_len, max_len)].
    compute_totals(segments): motif_total, sum_var_min, sum_var_max, total_min, total_max.
    assert_contig_validity(segments): structural checks.

This module is meant to be the single source of truth for structural motif/linker
segmentation in the pipeline (motif.py, mpnn.py, eva.py, driver.py).
"""

from dataclasses import dataclass
from typing import List, Tuple, Union
import re


@dataclass
class VarSeg:
    kind: str  # "var"
    min_len: int
    max_len: int


@dataclass
class MotifSeg:
    kind: str  # "motif"
    chain: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1


Segment = Union[VarSeg, MotifSeg]


_var_re = re.compile(r"^(\d+)-(\d+)$")
_motif_re = re.compile(r"^([A-Za-z])(\d+)-(\d+)$")


def parse_contig_after(contig: str) -> List[Segment]:
    """
    Parse contig_after string into a list of VarSeg / MotifSeg with validation.
    Enforces var/motif alternation and start/end with var.
    Raises ValueError on any invalid pattern.
    """
    if contig is None:
        raise ValueError("contig_after is required")
    parts = [p.strip() for p in contig.split(";") if p.strip()]
    if not parts:
        raise ValueError("contig_after is empty")

    segments: List[Segment] = []
    for tok in parts:
        m_var = _var_re.match(tok)
        if m_var:
            a, b = int(m_var.group(1)), int(m_var.group(2))
            if a > b:
                raise ValueError(f"var segment '{tok}' has min > max")
            segments.append(VarSeg(kind="var", min_len=a, max_len=b))
            continue
        m_motif = _motif_re.match(tok)
        if m_motif:
            chain, s, e = m_motif.group(1), int(m_motif.group(2)), int(m_motif.group(3))
            if s > e:
                s, e = e, s
            segments.append(MotifSeg(kind="motif", chain=chain, start=s, end=e))
            continue
        raise ValueError(f"Invalid segment token in contig_after: '{tok}'")

    assert_contig_validity(segments)
    return segments


def assert_contig_validity(segments: List[Segment]):
    kinds = [s.kind for s in segments]
    if not kinds:
        raise ValueError("contig_after produced no segments")
    if kinds[0] != "var" or kinds[-1] != "var":
        raise ValueError(f"contig_after must start/end with var; got {kinds}")
    for i in range(1, len(kinds)):
        if kinds[i] == kinds[i - 1]:
            raise ValueError(f"contig_after must alternate var/motif; got adjacent {kinds[i]}")


def motif_res_ranges(segments: List[Segment]) -> List[Tuple[str, int, int]]:
    return [(s.chain, s.start, s.end) for s in segments if isinstance(s, MotifSeg)]


def linker_ranges(segments: List[Segment]) -> List[Tuple[int, int]]:
    return [(s.min_len, s.max_len) for s in segments if isinstance(s, VarSeg)]


def compute_totals(segments: List[Segment]):
    motif_total = sum(s.length for s in segments if isinstance(s, MotifSeg))
    sum_var_min = sum(s.min_len for s in segments if isinstance(s, VarSeg))
    sum_var_max = sum(s.max_len for s in segments if isinstance(s, VarSeg))
    total_min = motif_total + sum_var_min
    total_max = motif_total + sum_var_max
    return motif_total, sum_var_min, sum_var_max, total_min, total_max


def check_total_len(total_len: Union[int, tuple, None], total_min: int, total_max: int):
    """
    Decide MIN/MAX TOTAL for SALAD based on optional total_len.
    支持：
        None -> 使用可行区间 [total_min, total_max]
        int  -> 固定总长（需落在可行区间）
        (a,b)tuple -> 指定总长区间，需完全落在可行区间
    Returns (min_total, max_total).
    """
    if total_len is None:
        return total_min, total_max
    if isinstance(total_len, tuple):
        min_req, max_req = total_len
        if min_req > max_req:
            raise ValueError(f"total_len 区间下限 {min_req} 大于上限 {max_req}")
        if not (total_min <= min_req and max_req <= total_max):
            raise ValueError(
                f"total_len 区间 [{min_req}, {max_req}] 超出可行范围 [{total_min}, {total_max}]"
            )
        return min_req, max_req
    if not (total_min <= total_len <= total_max):
        raise ValueError(
            f"total_len={total_len} outside feasible range [{total_min}, {total_max}]"
        )
    return total_len, total_len
