"""评分规则层：把客观指标映射成 0-5 分的多维记分卡。

设计：评价体系 = 4 维（音质 / 音乐性客观代理 / 场景 / 版权）+ 三层漏斗。
- 版权维度本版本只占位，标注"未接入"，不参与加权。
- 三层漏斗：先过"否决门"（命中任一直接 REJECT），否则按加权总分给
  PASS / REVIEW / REJECT 结论。

所有评分都返回 (分数, [中文理由列表])，便于在记分卡里逐条解释。
数值都做了边界兜底，输入异常不会让进程崩溃。
"""
from __future__ import annotations

from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# 默认配置：阈值 + 维度权重
# ---------------------------------------------------------------------------
DEFAULT_CONFIG: dict = {
    # 维度权重（版权不计权，故不在此列）
    "weights": {"音质": 0.4, "音乐性": 0.3, "场景": 0.3},

    # 否决门阈值
    "gate": {
        "min_duration": 5.0,        # 时长下限（秒）
        "max_duration": 600.0,      # 时长上限（秒）
        "min_active_ratio": 0.05,   # 低于此判近全静音
        "max_clipped_ratio": 0.01,  # 高于此判严重削波
    },

    # 音质评分阈值
    "quality": {
        "lufs_ideal": -14.0,        # 理想综合响度
        "lufs_lo": -16.0,           # 目标窗下限
        "lufs_hi": -9.0,            # 目标窗上限
        "crest_min_db": 6.0,        # 低于此视为被压死
        "noise_floor_max_dbfs": -40.0,  # 高于此视为本底噪声偏大
        "samplerate_min": 44100,    # 低于此扣分
    },

    # 音乐性（客观代理）评分阈值
    "musicality": {
        # 动态起伏(dB std)
        "dyn_min": 3.0,             # 下限，低于=偏平
        "dyn_good": 8.0,            # 达到此视为起伏充分
        # 段落对比
        "contrast_min": 20.0,       # 下限，低于=缺对比
        "contrast_good": 60.0,      # 达到此视为对比充分
        # 节奏：节拍稳定性 + onset 密度
        "tempo_stability_good": 0.8,    # 节拍稳定性达此视为很稳
        "onset_density_lo": 0.5,        # onset 密度理想窗下限（次/秒），低于=过稀疏
        "onset_density_hi": 8.0,        # onset 密度理想窗上限，高于=过密/碎
        # 频谱织体：平坦度 + 质心
        "flatness_max": 0.5,            # 频谱平坦度高于此=明显噪声化
        "centroid_lo_hz": 500.0,        # 质心理想窗下限(Hz)，低于=过闷
        "centroid_hi_hz": 6000.0,       # 质心理想窗上限(Hz)，高于=过尖锐
        # 声场：立体声宽度
        "stereo_width_good": 0.3,       # 立体声宽度达此视为有良好声场展宽
    },

    # 场景评分阈值
    "scene": {
        "ideal_lo": 10.0,           # 理想时长窗下限（秒）
        "ideal_hi": 300.0,          # 理想时长窗上限（秒）
        "bpm_tol": 5.0,             # 申报 BPM 与实测允许偏差
    },

    # 结论阈值（加权总分）
    "verdict": {
        "pass_min": 4.0,
        "review_min": 2.5,
    },
}


def _clamp(x: float, lo: float = 0.0, hi: float = 5.0) -> float:
    """把分数夹到 [lo, hi]，并兜底非有限值。"""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return lo
    if not np.isfinite(x):
        return lo
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# 否决门
# ---------------------------------------------------------------------------
def check_gate(audio, q, config: dict) -> list[str]:
    """检查否决门，返回命中的中文原因列表（空=未命中）。"""
    g = config.get("gate", DEFAULT_CONFIG["gate"])
    reasons: list[str] = []

    dur = getattr(audio, "duration", 0.0) or 0.0
    if dur < g["min_duration"]:
        reasons.append(
            f"时长 {dur:.2f}s 短于下限 {g['min_duration']:.0f}s（疑似无效片段）"
        )
    elif dur > g["max_duration"]:
        reasons.append(
            f"时长 {dur:.1f}s 超过上限 {g['max_duration']:.0f}s（超长，需人工确认）"
        )

    if q.active_ratio < g["min_active_ratio"]:
        reasons.append(
            f"有效声音占比仅 {q.active_ratio:.3f}（<{g['min_active_ratio']}），近乎全静音"
        )

    if q.clipped_ratio > g["max_clipped_ratio"]:
        reasons.append(
            f"削波采样占比 {q.clipped_ratio:.4f}（>{g['max_clipped_ratio']}），严重削波失真"
        )

    return reasons


# ---------------------------------------------------------------------------
# 音质评分
# ---------------------------------------------------------------------------
def score_quality(audio, q, config: dict) -> tuple[float, list[str]]:
    """音质评分 0-5，从满分起按各子项扣分。"""
    cfg = config.get("quality", DEFAULT_CONFIG["quality"])
    score = 5.0
    reasons: list[str] = []

    # LUFS 响度：在目标窗内不扣，越偏窗外越扣（每 1dB 扣 0.4，最多扣 2）
    lufs = q.lufs
    if lufs <= -65.0:
        score -= 2.0
        reasons.append(f"综合响度 {lufs:.1f} LUFS 极低（近静音/未做响度归一）")
    elif lufs < cfg["lufs_lo"]:
        off = cfg["lufs_lo"] - lufs
        pen = min(off * 0.4, 2.0)
        score -= pen
        reasons.append(
            f"响度 {lufs:.1f} LUFS 偏低于目标窗[{cfg['lufs_lo']},{cfg['lufs_hi']}]，扣{pen:.1f}"
        )
    elif lufs > cfg["lufs_hi"]:
        off = lufs - cfg["lufs_hi"]
        pen = min(off * 0.4, 2.0)
        score -= pen
        reasons.append(
            f"响度 {lufs:.1f} LUFS 偏高于目标窗[{cfg['lufs_lo']},{cfg['lufs_hi']}]，扣{pen:.1f}"
        )
    else:
        reasons.append(f"响度 {lufs:.1f} LUFS 处于目标窗内（理想 {cfg['lufs_ideal']}）")

    # 削波（未到否决门但仍有削波也要扣）
    if q.clipped_ratio > 0:
        pen = min(q.clipped_ratio * 200.0, 1.5)
        score -= pen
        reasons.append(f"存在削波采样占比 {q.clipped_ratio:.5f}，扣{pen:.1f}")

    # 动态范围（crest factor）：太小说明被压死
    if q.crest_db < cfg["crest_min_db"]:
        pen = min((cfg["crest_min_db"] - q.crest_db) * 0.3, 1.5)
        score -= pen
        reasons.append(
            f"波峰因数 {q.crest_db:.1f}dB 偏小（<{cfg['crest_min_db']}），动态被压缩，扣{pen:.1f}"
        )

    # 本底噪声
    if q.noise_floor_dbfs > cfg["noise_floor_max_dbfs"]:
        pen = min((q.noise_floor_dbfs - cfg["noise_floor_max_dbfs"]) * 0.1, 1.5)
        score -= pen
        reasons.append(
            f"本底噪声 {q.noise_floor_dbfs:.1f}dBFS 偏高（>{cfg['noise_floor_max_dbfs']}），扣{pen:.1f}"
        )

    # 采样率
    sr = getattr(audio, "samplerate", 0) or 0
    if sr < cfg["samplerate_min"]:
        score -= 1.0
        reasons.append(f"采样率 {sr}Hz 低于 {cfg['samplerate_min']}Hz，高频细节受限，扣1.0")

    if not reasons:
        reasons.append("各项音质指标均在合理范围")
    return _clamp(score), reasons


# ---------------------------------------------------------------------------
# 音乐性（客观代理）评分
# ---------------------------------------------------------------------------
def _lin(x: float, lo: float, hi: float) -> float:
    """把 x 从 [lo,hi] 线性映射到 [0,1] 并夹紧；hi<=lo 时退化为阶跃。"""
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return float(max(0.0, min(1.0, (x - lo) / (hi - lo))))


def score_musicality(features, config: dict) -> tuple[float, list[str]]:
    """音乐性客观代理评分 0-5。

    由多个子分量（各 0-5）取平均得到，子分量包括：动态、节奏、频谱织体、
    声场（单声道则跳过不计入平均）、段落对比。明确不是真实音乐性评价，
    仅为可由信号处理直接计算的客观代理量化指标。
    """
    cfg = config.get("musicality", DEFAULT_CONFIG["musicality"])
    reasons: list[str] = [
        "说明：以下为客观代理评分，真实音乐性需专门模型 + 人工听审"
    ]

    dyn = getattr(features, "dynamic_variation", 0.0) or 0.0
    contrast = getattr(features, "section_contrast", 0.0) or 0.0
    tempo_stab = getattr(features, "tempo_stability", 0.0) or 0.0
    onset_den = getattr(features, "onset_density", 0.0) or 0.0
    flatness = getattr(features, "spectral_flatness", 0.0) or 0.0
    centroid = getattr(features, "spectral_centroid_hz", 0.0) or 0.0
    width = getattr(features, "stereo_width", 0.0) or 0.0

    subscores: list[float] = []

    # --- 动态子分量（0-5）：沿用动态起伏阈值 ---
    dyn_sub = 5.0 * _lin(dyn, cfg["dyn_min"], cfg["dyn_good"])
    subscores.append(dyn_sub)
    if dyn <= cfg["dyn_min"]:
        reasons.append(f"动态：起伏 {dyn:.1f}dB 偏小（≤{cfg['dyn_min']}），音量近乎平铺，{dyn_sub:.1f}/5")
    elif dyn >= cfg["dyn_good"]:
        reasons.append(f"动态：起伏 {dyn:.1f}dB 充分（≥{cfg['dyn_good']}），{dyn_sub:.1f}/5")
    else:
        reasons.append(f"动态：起伏 {dyn:.1f}dB 中等，{dyn_sub:.1f}/5")

    # --- 节奏子分量（0-5）：节拍稳定性 + onset 密度（理想窗内满分，太稀疏/太密扣分）---
    stab_part = _lin(tempo_stab, 0.0, cfg["tempo_stability_good"])  # 0-1
    if onset_den <= 0:
        density_part = 0.0
    elif onset_den < cfg["onset_density_lo"]:
        density_part = _lin(onset_den, 0.0, cfg["onset_density_lo"])  # 过稀疏扣分
    elif onset_den <= cfg["onset_density_hi"]:
        density_part = 1.0
    else:
        # 过密：超出上限后线性回落，到 2 倍上限降为 0
        density_part = max(0.0, 1.0 - (onset_den - cfg["onset_density_hi"]) / cfg["onset_density_hi"])
    rhythm_sub = 5.0 * (0.5 * stab_part + 0.5 * density_part)
    subscores.append(rhythm_sub)
    reasons.append(
        f"节奏：节拍稳定性 {tempo_stab:.2f}、onset密度 {onset_den:.2f}次/秒"
        f"（理想窗[{cfg['onset_density_lo']},{cfg['onset_density_hi']}]），{rhythm_sub:.1f}/5"
    )

    # --- 频谱织体子分量（0-5）：平坦度过高=噪声化扣分；质心过极端扣分 ---
    # 平坦度：0 时满分，达 flatness_max 时降为 0
    flat_part = max(0.0, 1.0 - _lin(flatness, 0.0, cfg["flatness_max"]))
    # 质心：在理想窗内满分，窗外按相对距离线性回落
    lo, hi = cfg["centroid_lo_hz"], cfg["centroid_hi_hz"]
    if centroid <= 0:
        centroid_part = 0.0
    elif centroid < lo:
        centroid_part = max(0.0, centroid / lo)
    elif centroid <= hi:
        centroid_part = 1.0
    else:
        centroid_part = max(0.0, 1.0 - (centroid - hi) / hi)
    texture_sub = 5.0 * (0.5 * flat_part + 0.5 * centroid_part)
    subscores.append(texture_sub)
    if flatness >= cfg["flatness_max"]:
        reasons.append(
            f"频谱织体：平坦度 {flatness:.3f} 偏高（≥{cfg['flatness_max']}），偏噪声化；"
            f"质心 {centroid:.0f}Hz，{texture_sub:.1f}/5"
        )
    else:
        reasons.append(
            f"频谱织体：平坦度 {flatness:.3f}（越低越有音调）、质心 {centroid:.0f}Hz"
            f"（理想窗[{lo:.0f},{hi:.0f}]Hz），{texture_sub:.1f}/5"
        )

    # --- 声场子分量（0-5）：立体声宽度；单声道（width<=0）跳过不计入平均 ---
    if width > 0:
        field_sub = 5.0 * _lin(width, 0.0, cfg["stereo_width_good"])
        subscores.append(field_sub)
        reasons.append(
            f"声场：立体声宽度 {width:.2f}（达 {cfg['stereo_width_good']} 视为良好展宽），{field_sub:.1f}/5"
        )
    else:
        reasons.append("声场：单声道或无展宽信息，跳过不计入平均")

    # --- 段落对比子分量（0-5）：沿用阈值 ---
    con_sub = 5.0 * _lin(contrast, cfg["contrast_min"], cfg["contrast_good"])
    subscores.append(con_sub)
    if contrast <= cfg["contrast_min"]:
        reasons.append(f"段落对比：{contrast:.1f} 偏小（≤{cfg['contrast_min']}），结构单一，{con_sub:.1f}/5")
    elif contrast >= cfg["contrast_good"]:
        reasons.append(f"段落对比：{contrast:.1f} 充分（≥{cfg['contrast_good']}），{con_sub:.1f}/5")
    else:
        reasons.append(f"段落对比：{contrast:.1f} 中等，{con_sub:.1f}/5")

    final = sum(subscores) / len(subscores) if subscores else 0.0
    reasons.append(f"音乐性综合（{len(subscores)}个子分量平均）= {final:.2f}/5")
    return _clamp(final), reasons


# ---------------------------------------------------------------------------
# 场景评分
# ---------------------------------------------------------------------------
def score_scene(audio, features, declared: Optional[dict], config: dict
                ) -> tuple[float, list[str]]:
    """场景评分 0-5：时长适配 + 可选的申报标签真实性校验。"""
    cfg = config.get("scene", DEFAULT_CONFIG["scene"])
    reasons: list[str] = []
    dur = getattr(audio, "duration", 0.0) or 0.0

    # 时长适配 -> 基础 3 分
    if cfg["ideal_lo"] <= dur <= cfg["ideal_hi"]:
        time_score = 3.0
        reasons.append(
            f"时长 {dur:.1f}s 处于常用场景窗[{cfg['ideal_lo']:.0f},{cfg['ideal_hi']:.0f}]s"
        )
    else:
        # 偏离理想窗按距离线性扣，最低 1 分
        if dur < cfg["ideal_lo"]:
            off = cfg["ideal_lo"] - dur
            ref = cfg["ideal_lo"]
        else:
            off = dur - cfg["ideal_hi"]
            ref = cfg["ideal_hi"]
        time_score = max(1.0, 3.0 - 2.0 * (off / max(ref, 1.0)))
        reasons.append(f"时长 {dur:.1f}s 偏离常用场景窗，时长分 {time_score:.1f}/3")

    # 标签真实性 -> 额外 2 分
    if declared:
        label_score = 2.0
        # BPM 校验
        dec_bpm = declared.get("bpm")
        if dec_bpm is not None:
            meas_bpm = getattr(features, "bpm", 0.0) or 0.0
            try:
                diff = abs(float(dec_bpm) - meas_bpm)
            except (TypeError, ValueError):
                diff = None
            if diff is None:
                reasons.append(f"申报 BPM={dec_bpm} 无法解析，跳过校验")
            elif meas_bpm <= 0:
                reasons.append(f"实测 BPM 不可用，无法校验申报 BPM={dec_bpm}")
            elif diff <= cfg["bpm_tol"]:
                reasons.append(f"申报 BPM={dec_bpm} 与实测 {meas_bpm:.1f} 吻合")
            else:
                label_score -= 1.0
                reasons.append(
                    f"申报 BPM={dec_bpm} 与实测 {meas_bpm:.1f} 偏差 {diff:.1f}（>{cfg['bpm_tol']}），标签存疑，扣1.0"
                )
        # 调性校验
        dec_key = declared.get("key")
        if dec_key is not None:
            meas_key = getattr(features, "key", "unknown")
            if meas_key == "unknown":
                reasons.append(f"实测调性不可用，无法校验申报 key={dec_key}")
            elif str(dec_key).strip().lower() == str(meas_key).strip().lower():
                reasons.append(f"申报 key={dec_key} 与实测 {meas_key} 吻合")
            else:
                label_score -= 1.0
                reasons.append(
                    f"申报 key={dec_key} 与实测 {meas_key} 不符，标签存疑，扣1.0"
                )
        label_score = max(0.0, label_score)
        return _clamp(time_score + label_score), reasons
    else:
        # 无申报标签：只按时长给分，并注明信息不足
        reasons.append("无申报标签（bpm/key），仅按时长评分；精确场景匹配需更多业务信息")
        # 把基础时长分按比例放大到 5 分制（3 分 -> 5 分制下乘 5/3）
        return _clamp(time_score * (5.0 / 3.0)), reasons


# ---------------------------------------------------------------------------
# 版权（占位）
# ---------------------------------------------------------------------------
def score_copyright() -> dict:
    """版权维度占位：本版本未接入指纹检测。"""
    return {
        "score": None,
        "status": "未接入",
        "reasons": ["版权指纹检测未接入（本版本跳过），接口已在 fingerprint.py 预留"],
    }


# ---------------------------------------------------------------------------
# 顶层评估
# ---------------------------------------------------------------------------
def evaluate(audio, quality_metrics, features, declared: Optional[dict] = None,
             config: dict = DEFAULT_CONFIG) -> dict:
    """对单个音频生成完整记分卡。

    参数:
        audio: probe.Audio 实例（取 duration / samplerate）。
        quality_metrics: quality.QualityMetrics 实例。
        features: features.MusicFeatures 实例。
        declared: 可选的申报标签 {"bpm":..,"key":..}，用于场景标签校验。
        config: 阈值与权重配置，默认 DEFAULT_CONFIG。
    返回:
        dict 记分卡：含各维度分+理由、加权总分、结论。
    """
    config = config or DEFAULT_CONFIG
    weights = config.get("weights", DEFAULT_CONFIG["weights"])
    verdict_cfg = config.get("verdict", DEFAULT_CONFIG["verdict"])

    q_score, q_reasons = score_quality(audio, quality_metrics, config)
    m_score, m_reasons = score_musicality(features, config)
    s_score, s_reasons = score_scene(audio, features, declared, config)
    copyright_dim = score_copyright()

    dimensions = {
        "音质": {"score": round(q_score, 2), "weight": weights["音质"], "reasons": q_reasons},
        "音乐性": {"score": round(m_score, 2), "weight": weights["音乐性"], "reasons": m_reasons},
        "场景": {"score": round(s_score, 2), "weight": weights["场景"], "reasons": s_reasons},
        "版权": copyright_dim,
    }

    # 加权总分（版权不计权）；权重和兜底归一
    w_sum = weights["音质"] + weights["音乐性"] + weights["场景"]
    w_sum = w_sum if w_sum > 0 else 1.0
    total = (
        q_score * weights["音质"]
        + m_score * weights["音乐性"]
        + s_score * weights["场景"]
    ) / w_sum
    total = round(_clamp(total), 2)

    # 三层漏斗结论
    gate_reasons = check_gate(audio, quality_metrics, config)
    if gate_reasons:
        verdict = "REJECT"
        verdict_reason = "命中否决门：" + "；".join(gate_reasons)
    elif total >= verdict_cfg["pass_min"]:
        verdict = "PASS"
        verdict_reason = f"加权总分 {total} ≥ {verdict_cfg['pass_min']}"
    elif total >= verdict_cfg["review_min"]:
        verdict = "REVIEW"
        verdict_reason = (
            f"加权总分 {total} 处于 [{verdict_cfg['review_min']},{verdict_cfg['pass_min']})，建议人工复核"
        )
    else:
        verdict = "REJECT"
        verdict_reason = f"加权总分 {total} < {verdict_cfg['review_min']}"

    return {
        "file": getattr(audio, "path", ""),
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "total_score": total,
        "gate_failed": bool(gate_reasons),
        "gate_reasons": gate_reasons,
        "dimensions": dimensions,
        # 原始指标快照，便于追溯
        "metrics": quality_metrics.to_dict() if hasattr(quality_metrics, "to_dict") else {},
        "features": features.to_dict() if hasattr(features, "to_dict") else {},
        "declared": declared,
    }
