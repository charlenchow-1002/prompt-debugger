#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机评(E列) vs 人工(K~P列) 一致性诊断。

用法: python analyze_alignment.py <xlsx路径>
输出: 总分一致率、五维一致率与松/严方向、错判归因、可修复上限模拟。
"""
import sys
import json
import itertools
import collections

import openpyxl

DIMS = ["核心信息前置", "重点加粗", "分点标题", "结构分点", "表格插入"]
HUMAN_COL = dict(zip(DIMS, range(10, 15)))  # K..O
COL_MACHINE_TOTAL = 4                        # E
COL_OUTPUT_JSON = 7                          # H
COL_HUMAN_TOTAL = 15                         # P


def load(path):
    ws = openpyxl.load_workbook(path, data_only=True)["Sheet1"]
    recs = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        try:
            out = json.loads(r[COL_OUTPUT_JSON]) if r[COL_OUTPUT_JSON] else {}
        except (TypeError, ValueError):
            out = {}
        recs.append({
            "idx": r[0],
            "query": r[1],
            "answer": r[2],
            "mtot": r[COL_MACHINE_TOTAL],
            "htot": r[COL_HUMAN_TOTAL],
            "mach": {d: out.get(d + "-得分") for d in DIMS},
            "app": {d: out.get(d + "-适用") for d in DIMS},
            "reason": {d: out.get(d + "-理由", "") for d in DIMS},
            "human": {d: r[HUMAN_COL[d]] for d in DIMS},
        })
    return recs


def report(recs):
    n = len(recs)
    agree = sum(1 for x in recs if x["mtot"] == x["htot"])
    print(f"样本数 {n}   总分一致率 {agree}/{n} = {agree / n:.0%}")
    qu4 = sum(1 for x in recs if (x["mtot"] >= 4) == (x["htot"] >= 4))
    print(f"QU4+ 一致率 {qu4}/{n} = {qu4 / n:.0%}\n")

    print("五维诊断（机松=机器给1人工给0，即误判为合格）")
    for d in DIMS:
        same = sum(1 for x in recs if x["mach"][d] == x["human"][d])
        loose = sum(1 for x in recs if x["mach"][d] == 1 and x["human"][d] == 0)
        tight = sum(1 for x in recs if x["mach"][d] == 0 and x["human"][d] == 1)
        m1 = sum(1 for x in recs if x["mach"][d] == 1)
        h1 = sum(1 for x in recs if x["human"][d] == 1)
        print(f"  {d}: 一致 {same / n:>4.0%} | 机松 {loose:>2} 机严 {tight:>2} "
              f"| 机器合格率 {m1 / n:>4.0%} 人工合格率 {h1 / n:>4.0%}")

    print("\n方向性：机器打分高于人工的行数 "
          f"{sum(1 for x in recs if x['mtot'] > x['htot'])}，低于 "
          f"{sum(1 for x in recs if x['mtot'] < x['htot'])}")

    print("\n算术自检（五项之和 != 输出总分）")
    for x in recs:
        s = sum(v for v in x["mach"].values() if v is not None)
        if s != x["mtot"]:
            print(f"  #{x['idx']} {x['query'][:24]} 五项和={s} 输出总分={x['mtot']}")

    print("\n「不适用=1」的滥用（机器判不适用，人工判0）")
    for d in DIMS:
        bad = [x["idx"] for x in recs if x["app"][d] is False and x["human"][d] == 0]
        na = sum(1 for x in recs if x["app"][d] is False)
        print(f"  {d}: 不适用 {na} 次，人工判0的 {len(bad)} 例 {bad}")

    print("\n修好指定维度后的总分一致率上限模拟")
    def sim(fix):
        c = 0
        for x in recs:
            t = sum(x["human"][d] if d in fix else x["mach"][d] for d in DIMS)
            c += (t == x["htot"])
        return c / len(recs)
    for k in (1, 2, 3):
        best = sorted(((sim(set(s)), s) for s in itertools.combinations(DIMS, k)), reverse=True)[:3]
        for a, s in best:
            print(f"  修好 {'+'.join(s)} -> {a:.0%}")

    print("\n逐行错判维度")
    for x in recs:
        if x["mtot"] != x["htot"]:
            errs = [f"{d}(机{x['mach'][d]}/人{x['human'][d]})"
                    for d in DIMS if x["mach"][d] != x["human"][d]]
            print(f"  #{x['idx']:>2} 机{x['mtot']}/人{x['htot']} {x['query'][:26]} :: "
                  + ("、".join(errs) or "五维一致但总分不符(算术错误)"))


if __name__ == "__main__":
    report(load(sys.argv[1]))
