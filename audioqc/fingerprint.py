"""版权指纹检测（占位 / 接口预留）。

本版本 **不接入** 版权检测，仅提供一个稳定的接口占位，方便后续替换为
真实实现。规则层的版权维度因此始终返回"未接入"。

将来如何接入（设计备忘）：
    1. 安装 Chromaprint 的 `fpcalc`（macOS: `brew install chromaprint`）。
    2. 用 `fpcalc -json <file>` 生成音频指纹（duration + fingerprint）。
    3. 拿指纹去查 AcoustID 开放数据库（需申请 API key），或自建
       指纹库做相似比对，得到匹配的曲目/版权方。
    4. 把匹配结果（是否命中已知版权作品、相似度）回填到记分卡的
       "版权"维度，并据此影响最终结论。
本文件已预留 `is_available()` 与 `fingerprint()` 两个入口，
真实实现时只需替换内部逻辑即可，调用方无需改动。
"""
from __future__ import annotations

import shutil


def is_available() -> bool:
    """检测系统是否安装了 Chromaprint 的 fpcalc 可执行文件。"""
    return shutil.which("fpcalc") is not None


def fingerprint(path: str) -> dict:
    """生成版权指纹（占位）。

    当前永远返回未接入状态。真实实现见模块顶部备忘。
    """
    return {
        "available": False,
        "note": "版权指纹（Chromaprint/AcoustID）未接入，接口预留",
        # 附带探测结果，方便部署时排查环境
        "fpcalc_installed": is_available(),
        "path": path,
    }
