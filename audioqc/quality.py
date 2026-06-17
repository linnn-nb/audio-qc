"""音质维度：可全自动计算的客观指标。

LUFS响度 / 削波 / 动态范围 / 本底噪声 / 峰值。
所有指标只依赖波形，无需模型，结果稳定可复现。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


def _db(x: float) -> float:
    """线性幅度转 dBFS，带下限避免 log(0)。"""
    return 20.0 * np.log10(max(float(x), 1e-12))


@dataclass
class QualityMetrics:
    peak_dbfs: float          # 采样峰值
    rms_dbfs: float           # 整体 RMS 响度
    crest_db: float           # 峰值-RMS，动态范围代理
    lufs: float               # ITU-R BS.1770 综合响度
    clipped_samples: int      # 接近满刻度的采样数
    clipped_ratio: float      # 削波采样占比
    noise_floor_dbfs: float   # 本底噪声（最安静段 RMS）
    active_ratio: float       # 非静音占比（判全静音用）

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in asdict(self).items()}


def _noise_floor(mono: np.ndarray, sr: int) -> float:
    """用最安静的若干帧 RMS 估本底噪声。"""
    win = max(int(sr * 0.05), 1)            # 50ms 帧
    n = len(mono) // win
    if n < 2:
        return _db(np.sqrt(np.mean(mono ** 2)) if mono.size else 0.0)
    frames = mono[: n * win].reshape(n, win)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    quiet = np.percentile(frame_rms, 10)    # 第10百分位 ≈ 安静段
    return _db(quiet)


def analyze(mono: np.ndarray, stereo: np.ndarray, sr: int) -> QualityMetrics:
    """mono 用于多数指标，stereo (samples, channels) 用于 LUFS。"""
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0

    # 削波：接近满刻度(±1.0)的采样
    clip_thresh = 0.999
    clipped = int(np.sum(np.abs(mono) >= clip_thresh))
    clipped_ratio = clipped / mono.size if mono.size else 0.0

    # 非静音占比：高于本底一定阈值的采样
    active = float(np.mean(np.abs(mono) > 10 ** (-50 / 20))) if mono.size else 0.0

    # LUFS（短信号或全静音会异常，兜底为 -inf 用的占位）
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        lufs = float(meter.integrated_loudness(stereo))
        if not np.isfinite(lufs):
            lufs = -70.0
    except Exception:
        lufs = -70.0

    peak_db = _db(peak)
    rms_db = _db(rms)
    return QualityMetrics(
        peak_dbfs=peak_db,
        rms_dbfs=rms_db,
        crest_db=peak_db - rms_db,
        lufs=lufs,
        clipped_samples=clipped,
        clipped_ratio=clipped_ratio,
        noise_floor_dbfs=_noise_floor(mono, sr),
        active_ratio=active,
    )
