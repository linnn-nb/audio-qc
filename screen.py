#!/usr/bin/env python3
"""audio-qc 命令行入口：批量音频质检。

用法:
    python screen.py <path> [--config config.json] [-o report.json] [--labels labels.json]

<path> 可以是单个音频文件或目录（目录递归扫描支持的音频格式）。
对每个文件执行：解码 -> 音质分析 -> 音乐性特征 -> 规则评分 -> 记分卡。
单个文件解码失败不会中断批处理，会记为 REJECT（原因：无法解码）。
最后打印控制台报告并（可选）写出 JSON 结果。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from audioqc import probe, quality, features as feat, rules, report


# 支持的音频扩展名
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def find_audio_files(path: str) -> list[str]:
    """收集待检测的音频文件路径（文件直接返回；目录递归扫描）。"""
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        out = []
        for root, _dirs, files in os.walk(path):
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() in _AUDIO_EXTS:
                    out.append(os.path.join(root, f))
        return sorted(out)
    return []


def load_json(path: str, what: str) -> dict:
    """读取并解析 JSON 文件，出错给清晰提示后退出。"""
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception as e:
        print(f"错误：无法读取{what} {path}: {e}", file=sys.stderr)
        sys.exit(2)


def _rejected_card(path: str, reason: str) -> dict:
    """构造一个"无法解码"的 REJECT 记分卡，保证批处理不崩。"""
    return {
        "file": path,
        "verdict": "REJECT",
        "verdict_reason": reason,
        "total_score": None,
        "gate_failed": True,
        "gate_reasons": [reason],
        "dimensions": {
            "音质": {"score": None, "reasons": [reason]},
            "音乐性": {"score": None, "reasons": [reason]},
            "场景": {"score": None, "reasons": [reason]},
            "版权": rules.score_copyright(),
        },
        "metrics": {},
        "features": {},
        "declared": None,
    }


def process_file(path: str, config: dict, declared: dict | None) -> dict:
    """对单个文件完整跑一遍流水线，异常兜底为 REJECT。"""
    try:
        audio = probe.load(path)
    except Exception as e:
        return _rejected_card(path, f"无法解码: {e}")

    try:
        mono = audio.mono
        q = quality.analyze(mono, audio.data, audio.samplerate)
        features = feat.extract(mono, audio.samplerate, stereo=audio.data)
        return rules.evaluate(audio, q, features, declared=declared, config=config)
    except Exception as e:
        # 解码成功但分析阶段异常：仍不崩，记 REJECT 并附原因
        return _rejected_card(path, f"分析失败: {e}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="audio-qc：音频投稿/训练数据自动质检（多维记分卡 + 三层漏斗）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("path", help="音频文件或目录（目录递归扫描）")
    parser.add_argument("--config", help="阈值/权重配置 JSON（覆盖默认）")
    parser.add_argument("-o", "--output", help="结果 JSON 输出路径")
    parser.add_argument(
        "--labels",
        help='申报标签 JSON，形如 {"文件名.wav": {"bpm":120,"key":"A minor"}}',
    )
    args = parser.parse_args(argv)

    # 配置
    config = rules.DEFAULT_CONFIG
    if args.config:
        user_cfg = load_json(args.config, "配置文件")
        # 浅合并：用户提供的顶层键覆盖默认，子项做一层合并
        config = {**rules.DEFAULT_CONFIG}
        for k, v in user_cfg.items():
            if isinstance(v, dict) and isinstance(config.get(k), dict):
                config[k] = {**config[k], **v}
            else:
                config[k] = v

    # 申报标签（按 basename 匹配）
    labels = {}
    if args.labels:
        labels = load_json(args.labels, "标签文件")

    files = find_audio_files(args.path)
    if not files:
        print(f"未找到可处理的音频文件: {args.path}", file=sys.stderr)
        return 1

    print(f"发现 {len(files)} 个音频文件，开始质检……")
    cards = []
    for path in files:
        declared = labels.get(os.path.basename(path)) or labels.get(path)
        card = process_file(path, config, declared)
        cards.append(card)
        print(f"  [{card['verdict']:<6}] {os.path.basename(path)}")

    summary = report.summarize(cards)
    report.print_report(cards, summary)

    if args.output:
        result = {"summary": summary, "results": cards}
        try:
            with open(args.output, "w", encoding="utf-8") as fp:
                json.dump(result, fp, ensure_ascii=False, indent=2)
            print(f"结果已写入: {args.output}")
        except Exception as e:
            print(f"错误：写入结果失败 {args.output}: {e}", file=sys.stderr)
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
