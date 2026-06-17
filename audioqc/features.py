"""音乐性维度的客观特征提取。

注意：这里提取的是 **可计算的客观代理特征**（BPM/调性/动态起伏/段落对比/
节拍稳定性/节奏密度/频谱平坦度/频谱质心/频段能量平衡/立体声宽度），
不是真正意义上的"音乐性"。真实音乐性评价需要专门模型 + 人工听审，
本模块只负责给出稳定、可复现的数值供规则层参考。

所有计算都包了 try/except 与数值兜底：空数组、超短信号、解码异常
都不会让进程崩溃，而是退回到中性默认值。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

# 音名表（半音序，对应 chroma 的 12 维）
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler 调性模板（大调 / 小调）
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)


@dataclass
class MusicFeatures:
    """音乐性客观代理特征。"""

    bpm: float                   # 估计速度（每分钟拍数）
    key: str                     # 估计调性，如 "A minor"；失败为 "unknown"
    key_confidence: float        # 调性估计的相关系数（0-1，越高越可信）
    dynamic_variation: float     # 帧级 RMS(dB) 标准差，越大=动态起伏越明显
    section_contrast: float      # 三段 MFCC 均值两两欧氏距离均值，越大=段落对比越强

    # --- 新增：信号处理可直接算的客观特征 ---
    tempo_stability: float       # 节拍稳定性 0-1：1/(1+拍间隔变异系数CV)，越接近1越稳；无法检测=0
    onset_density: float         # 节奏密度（次/秒）：onset 数 / 时长
    spectral_flatness: float     # 频谱平坦度 0-1：接近1=噪声化/接近0=越有音调
    spectral_centroid_hz: float  # 频谱质心(Hz)：反映音色明暗
    low_ratio: float             # 低频(<250Hz)能量占比
    mid_ratio: float             # 中频(250-4000Hz)能量占比
    high_ratio: float            # 高频(>4000Hz)能量占比
    stereo_width: float          # 立体声宽度 0-1：clip(1-左右声道相关系数,0,1)；单声道=0

    def to_dict(self) -> dict:
        return {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in asdict(self).items()
        }


def _estimate_bpm(mono: np.ndarray, sr: int) -> float:
    """用 librosa 节拍跟踪估 BPM；tempo 可能是数组，取首元素。"""
    try:
        import librosa

        if mono.size < sr:  # 不足 1 秒，节拍跟踪无意义
            return 0.0
        tempo, _ = librosa.beat.beat_track(y=mono, sr=sr)
        bpm = float(np.atleast_1d(tempo)[0])
        return bpm if np.isfinite(bpm) and bpm > 0 else 0.0
    except Exception:
        return 0.0


def _estimate_key(mono: np.ndarray, sr: int) -> tuple[str, float]:
    """用 chroma + Krumhansl-Schmuckler 模板估调性。

    返回 (调性字符串, 相关系数置信度)。失败返回 ("unknown", 0.0)。
    """
    try:
        import librosa

        if mono.size < sr // 2:  # 信号太短，chroma 不可靠
            return "unknown", 0.0

        chroma = librosa.feature.chroma_cqt(y=mono, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)  # 12 维
        if not np.all(np.isfinite(chroma_mean)) or np.allclose(chroma_mean, 0):
            return "unknown", 0.0

        best_corr = -np.inf
        best_key = "unknown"
        # 对 12 个旋转分别和大调/小调模板算相关系数
        for shift in range(12):
            rotated = np.roll(chroma_mean, -shift)
            for template, mode in ((_KS_MAJOR, "major"), (_KS_MINOR, "minor")):
                corr = _safe_corr(rotated, template)
                if corr > best_corr:
                    best_corr = corr
                    best_key = f"{_NOTE_NAMES[shift]} {mode}"

        conf = float(max(best_corr, 0.0)) if np.isfinite(best_corr) else 0.0
        return best_key, conf
    except Exception:
        return "unknown", 0.0


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """皮尔逊相关系数，零方差/异常时退回 -inf。"""
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return -np.inf
    corr = np.corrcoef(a, b)[0, 1]
    return float(corr) if np.isfinite(corr) else -np.inf


def _dynamic_variation(mono: np.ndarray, sr: int) -> float:
    """帧级 RMS(dB) 的标准差，衡量动态起伏。

    越大表示音量有明显起伏（不是一条平铺的直线）。
    """
    try:
        win = max(int(sr * 0.05), 1)  # 约 50ms 一帧
        n = mono.size // win
        if n < 2:
            return 0.0
        frames = mono[: n * win].reshape(n, win)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        # 转 dB（带下限避免 log(0)），只看有声帧避免静音段拉低
        frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-7))
        std = float(np.std(frame_db))
        return std if np.isfinite(std) else 0.0
    except Exception:
        return 0.0


def _section_contrast(mono: np.ndarray, sr: int) -> float:
    """把信号等分 3 段，各算 MFCC 均值向量，求两两欧氏距离均值。

    越大表示不同段落音色差异越明显（可能存在主歌/副歌/桥段对比）。
    """
    try:
        import librosa

        if mono.size < sr:  # 不足 1 秒，分段无意义
            return 0.0
        seg_len = mono.size // 3
        if seg_len < int(sr * 0.1):  # 单段太短
            return 0.0

        means = []
        for i in range(3):
            seg = mono[i * seg_len : (i + 1) * seg_len]
            mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13)
            means.append(np.mean(mfcc, axis=1))

        dists = [
            np.linalg.norm(means[0] - means[1]),
            np.linalg.norm(means[0] - means[2]),
            np.linalg.norm(means[1] - means[2]),
        ]
        avg = float(np.mean(dists))
        return avg if np.isfinite(avg) else 0.0
    except Exception:
        return 0.0


def _tempo_stability(mono: np.ndarray, sr: int) -> float:
    """节拍稳定性 0-1：检测 beat frames，算相邻拍间隔的变异系数 CV，
    稳定性 = 1/(1+CV)。越接近 1 越稳。无法检测返回 0。"""
    try:
        import librosa

        if mono.size < 2 * sr:  # 不足 2 秒无法可靠取得多个拍间隔
            return 0.0
        _tempo, beats = librosa.beat.beat_track(y=mono, sr=sr)
        beats = np.atleast_1d(np.asarray(beats))
        if beats.size < 3:  # 至少 3 拍才有 2 个间隔
            return 0.0
        intervals = np.diff(beats.astype(np.float64))
        intervals = intervals[intervals > 0]
        if intervals.size < 2:
            return 0.0
        mean = float(np.mean(intervals))
        if mean <= 0:
            return 0.0
        cv = float(np.std(intervals) / mean)
        if not np.isfinite(cv) or cv < 0:
            return 0.0
        stab = 1.0 / (1.0 + cv)
        return float(np.clip(stab, 0.0, 1.0)) if np.isfinite(stab) else 0.0
    except Exception:
        return 0.0


def _onset_density(mono: np.ndarray, sr: int) -> float:
    """节奏密度（次/秒）：onset 数 / 时长。失败返回 0。"""
    try:
        import librosa

        dur = mono.size / float(sr) if sr else 0.0
        if dur <= 0 or mono.size < sr // 4:
            return 0.0
        onsets = librosa.onset.onset_detect(y=mono, sr=sr, units="frames")
        density = float(len(onsets)) / dur
        return density if np.isfinite(density) and density >= 0 else 0.0
    except Exception:
        return 0.0


def _spectral_flatness(mono: np.ndarray) -> float:
    """频谱平坦度 0-1 均值：接近 1=噪声化，接近 0=越有音调。失败返回 0。"""
    try:
        import librosa

        if mono.size < 2048:
            return 0.0
        flat = librosa.feature.spectral_flatness(y=mono)
        val = float(np.mean(flat))
        return float(np.clip(val, 0.0, 1.0)) if np.isfinite(val) else 0.0
    except Exception:
        return 0.0


def _spectral_centroid(mono: np.ndarray, sr: int) -> float:
    """频谱质心(Hz)均值：反映音色明暗。失败返回 0。"""
    try:
        import librosa

        if mono.size < 2048:
            return 0.0
        cen = librosa.feature.spectral_centroid(y=mono, sr=sr)
        val = float(np.mean(cen))
        return val if np.isfinite(val) and val >= 0 else 0.0
    except Exception:
        return 0.0


def _spectral_balance(mono: np.ndarray, sr: int) -> tuple[float, float, float]:
    """功率谱分低(<250Hz)/中(250-4000)/高(>4000)三段，返回三者能量占比。
    总能量为 0 或失败返回 (0,0,0)。"""
    try:
        if mono.size < 256 or sr <= 0:
            return 0.0, 0.0, 0.0
        # 用 rfft 取功率谱
        spec = np.abs(np.fft.rfft(mono.astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(mono.size, d=1.0 / sr)
        total = float(np.sum(spec))
        if not np.isfinite(total) or total <= 0:
            return 0.0, 0.0, 0.0
        low = float(np.sum(spec[freqs < 250.0]))
        mid = float(np.sum(spec[(freqs >= 250.0) & (freqs < 4000.0)]))
        high = float(np.sum(spec[freqs >= 4000.0]))
        return low / total, mid / total, high / total
    except Exception:
        return 0.0, 0.0, 0.0


def _stereo_width(stereo: np.ndarray) -> float:
    """立体声宽度 0-1：左右声道相关系数 corr，width=clip(1-corr,0,1)。
    单声道/数据不足返回 0。"""
    try:
        if stereo is None:
            return 0.0
        arr = np.asarray(stereo, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            return 0.0
        left = arr[:, 0]
        right = arr[:, 1]
        if left.size < 2:
            return 0.0
        if np.std(left) < 1e-9 or np.std(right) < 1e-9:
            # 一个声道近静音/恒定：无法定义相关，视为无展宽信息
            return 0.0
        corr = np.corrcoef(left, right)[0, 1]
        if not np.isfinite(corr):
            return 0.0
        return float(np.clip(1.0 - corr, 0.0, 1.0))
    except Exception:
        return 0.0


def extract(mono: np.ndarray, sr: int, stereo: np.ndarray | None = None) -> MusicFeatures:
    """提取音乐性客观代理特征。

    参数:
        mono: 单声道一维波形 (float32)。
        sr: 采样率。
        stereo: 可选的 (samples, channels) 立体声数据，用于计算 stereo_width；
                None 或单声道时 stereo_width=0。
    返回:
        MusicFeatures —— 任何子项失败都退回中性默认值，不会抛异常。
    """
    mono = np.asarray(mono, dtype=np.float32).ravel()
    if mono.size == 0:
        return MusicFeatures(
            bpm=0.0, key="unknown", key_confidence=0.0,
            dynamic_variation=0.0, section_contrast=0.0,
            tempo_stability=0.0, onset_density=0.0,
            spectral_flatness=0.0, spectral_centroid_hz=0.0,
            low_ratio=0.0, mid_ratio=0.0, high_ratio=0.0,
            stereo_width=0.0,
        )

    bpm = _estimate_bpm(mono, sr)
    key, conf = _estimate_key(mono, sr)
    dyn = _dynamic_variation(mono, sr)
    contrast = _section_contrast(mono, sr)

    tempo_stab = _tempo_stability(mono, sr)
    onset_den = _onset_density(mono, sr)
    flatness = _spectral_flatness(mono)
    centroid = _spectral_centroid(mono, sr)
    low_r, mid_r, high_r = _spectral_balance(mono, sr)
    width = _stereo_width(stereo)

    return MusicFeatures(
        bpm=bpm,
        key=key,
        key_confidence=conf,
        dynamic_variation=dyn,
        section_contrast=contrast,
        tempo_stability=tempo_stab,
        onset_density=onset_den,
        spectral_flatness=flatness,
        spectral_centroid_hz=centroid,
        low_ratio=low_r,
        mid_ratio=mid_r,
        high_ratio=high_r,
        stereo_width=width,
    )
