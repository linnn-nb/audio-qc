"""音频解码与格式探测。

统一返回 float32 波形 (samples, channels) + 容器/编码信息。
WAV 等走 soundfile（能拿到位深），MP3 等压缩格式回退到 librosa（走 ffmpeg）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Audio:
    path: str
    samplerate: int
    channels: int
    duration: float          # 秒
    subtype: str             # 编码/位深，如 PCM_16；压缩格式为 "COMPRESSED"
    data: np.ndarray         # (samples, channels) float32, 范围约 [-1, 1]

    @property
    def mono(self) -> np.ndarray:
        """单声道视图，分析用。"""
        if self.data.ndim == 1:
            return self.data
        return self.data.mean(axis=1)


def load(path: str) -> Audio:
    """读取音频文件，失败抛 RuntimeError（交给上层判 REJECT）。"""
    if not os.path.isfile(path):
        raise RuntimeError(f"文件不存在: {path}")

    # 优先 soundfile：快，且能拿到子类型(位深)
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        info = sf.info(path)
        return Audio(
            path=path,
            samplerate=sr,
            channels=data.shape[1],
            duration=data.shape[0] / sr if sr else 0.0,
            subtype=info.subtype or "UNKNOWN",
            data=data,
        )
    except Exception:
        pass

    # 回退 librosa（处理 mp3/m4a 等）
    try:
        import librosa

        # sr=None 保留原采样率；mono=False 保留声道
        data, sr = librosa.load(path, sr=None, mono=False)
        data = np.asarray(data, dtype="float32")
        if data.ndim == 1:
            data = data[:, None]          # (samples, 1)
        else:
            data = data.T                 # librosa 给 (channels, samples) -> 转成 (samples, channels)
        return Audio(
            path=path,
            samplerate=int(sr),
            channels=data.shape[1],
            duration=data.shape[0] / sr if sr else 0.0,
            subtype="COMPRESSED",
            data=data,
        )
    except Exception as e:
        raise RuntimeError(f"无法解码音频: {e}") from e
