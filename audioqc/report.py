"""记分卡整理、批量汇总与控制台打印。

- normalize_card: 把单文件记分卡整理成精简可读 dict。
- summarize: 对一批记分卡做汇总（结论计数、通过率、BPM/调性分布）。
- print_report: 控制台漂亮打印（每文件一行 + 汇总）。
"""
from __future__ import annotations

import os
from collections import Counter


# 结论的中文标注与排序权重
_VERDICT_ORDER = {"PASS": 0, "REVIEW": 1, "REJECT": 2}


def normalize_card(card: dict) -> dict:
    """把完整记分卡整理成精简、面向展示的 dict。"""
    dims = card.get("dimensions", {})

    def _dim(name: str):
        d = dims.get(name, {})
        return {"score": d.get("score"), "reasons": d.get("reasons", [])}

    feats = card.get("features", {})
    return {
        "file": os.path.basename(card.get("file", "")),
        "path": card.get("file", ""),
        "verdict": card.get("verdict"),
        "verdict_reason": card.get("verdict_reason", ""),
        "total_score": card.get("total_score"),
        "音质": _dim("音质"),
        "音乐性": _dim("音乐性"),
        "场景": _dim("场景"),
        "版权": dims.get("版权", {}),
        "bpm": feats.get("bpm"),
        "key": feats.get("key"),
    }


def _bpm_bucket(bpm) -> str:
    """把 BPM 归到可读的速度档位。"""
    try:
        bpm = float(bpm)
    except (TypeError, ValueError):
        return "未知"
    if bpm <= 0:
        return "未知"
    if bpm < 70:
        return "<70 (慢)"
    if bpm < 90:
        return "70-90 (中慢)"
    if bpm < 110:
        return "90-110 (中速)"
    if bpm < 130:
        return "110-130 (中快)"
    if bpm < 150:
        return "130-150 (快)"
    return "≥150 (极快)"


def summarize(cards: list[dict]) -> dict:
    """对一批记分卡做汇总统计。"""
    total = len(cards)
    verdict_counts = Counter(c.get("verdict", "UNKNOWN") for c in cards)
    passed = verdict_counts.get("PASS", 0)
    pass_rate = (passed / total) if total else 0.0

    bpm_dist: Counter = Counter()
    key_dist: Counter = Counter()
    for c in cards:
        feats = c.get("features", {})
        bpm_dist[_bpm_bucket(feats.get("bpm"))] += 1
        key = feats.get("key") or "unknown"
        key_dist[key] += 1

    return {
        "total_files": total,
        "verdict_counts": dict(verdict_counts),
        "pass_rate": round(pass_rate, 3),
        "bpm_distribution": dict(bpm_dist),
        "key_distribution": dict(key_dist),
        "key_diversity": len([k for k in key_dist if k != "unknown"]),
    }


def _fmt_score(s) -> str:
    return f"{s:.1f}" if isinstance(s, (int, float)) else " - "


def print_report(cards: list[dict], summary: dict) -> None:
    """控制台漂亮打印：表头 + 每文件一行 + 理由摘要 + 汇总。"""
    print("\n" + "=" * 96)
    print("音频质检报告 (audio-qc)")
    print("=" * 96)

    header = (
        f"{'文件':<22}{'结论':<8}{'总分':>6}{'音质':>6}{'音乐':>6}"
        f"{'场景':>6}{'BPM':>7}  {'调性':<10}"
    )
    print(header)
    print("-" * 96)

    # 按结论严重度排序，REJECT 排后面更醒目
    ordered = sorted(
        cards, key=lambda c: _VERDICT_ORDER.get(c.get("verdict"), 9)
    )

    for c in ordered:
        nc = normalize_card(c)
        fname = nc["file"]
        if len(fname) > 20:
            fname = fname[:19] + "…"
        bpm = nc["bpm"]
        bpm_s = f"{bpm:.0f}" if isinstance(bpm, (int, float)) and bpm else " - "
        key_s = nc["key"] or "unknown"
        print(
            f"{fname:<22}{nc['verdict']:<8}{_fmt_score(nc['total_score']):>6}"
            f"{_fmt_score(nc['音质']['score']):>6}{_fmt_score(nc['音乐性']['score']):>6}"
            f"{_fmt_score(nc['场景']['score']):>6}{bpm_s:>7}  {key_s:<10}"
        )
        # 理由摘要：结论原因 + 各维度首条关键理由
        print(f"    └ 结论: {nc['verdict_reason']}")

    print("-" * 96)
    print("汇总")
    print(f"  文件总数 : {summary['total_files']}")
    print(f"  结论分布 : {summary['verdict_counts']}")
    print(f"  通过率   : {summary['pass_rate'] * 100:.1f}%")
    print(f"  BPM 分布 : {summary['bpm_distribution']}")
    print(f"  调性分布 : {summary['key_distribution']} （不同调性数={summary['key_diversity']}）")
    print("  注: 版权维度本版本未接入（占位）；音乐性为客观代理评分。")
    print("=" * 96 + "\n")
