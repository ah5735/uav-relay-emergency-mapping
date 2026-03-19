#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= 你只需要改这里 =========
Y_COL_KEY = "total_cap"      # y列名关键字（大小写不敏感，支持 total_cap(Mbps) 等）
FORCE_X_COL = None          # 例如 "Time step" / "time_step"；若为 None 则强制用行号当x
# =================================

# 字体/线条设置（更大）
FONT_BASE = 16
FONT_LABEL = 20
FONT_TICK = 16
FONT_LEGEND = 16
LINE_WIDTH = 2.4

FIG_W, FIG_H = 12.5, 7.2
DPI = 300
OUT_PNG = "total_cap_all_csv.png"


def normalize(s: str) -> str:
    return "".join(str(s).lower().strip().split())


def pick_y_column(columns):
    k = normalize(Y_COL_KEY)
    for c in columns:
        if k in normalize(c):
            return c
    return None


def legend_label_from_filename(fname: str) -> str:
    """
    文件名 -> 图例命名（按你第二张图）
    """
    stem = os.path.splitext(os.path.basename(fname))[0]
    s = normalize(stem)

    if any(k in s for k in ["central", "centralized", "static", "baseline", "center"]):
        return "Centralized deployment"
    if any(k in s for k in ["withoutppo", "woppo", "noppo", "no_ppo", "wo_ppo"]):
        return "CA-EHOP w/o PPO"
    if any(k in s for k in ["withouttrigger", "wotrig", "notrig", "no_trigger", "wo_trigger", "trigoff"]):
        return "CA-EHOP w/o Trig"
    if any(k in s for k in ["edehop", "ed-ehop", "ehop", "caehop", "ca-ehop"]):
        return "CA-EHOP"

    return stem


def main():
    csv_files = sorted(glob.glob(os.path.join(os.getcwd(), "*.csv")))
    if not csv_files:
        print("当前目录下没有找到任何 CSV 文件。")
        return

    plt.rcParams.update({
        "font.size": FONT_BASE,
        "axes.labelsize": FONT_LABEL,
        "xtick.labelsize": FONT_TICK,
        "ytick.labelsize": FONT_TICK,
        "legend.fontsize": FONT_LEGEND,
    })

    plt.figure(figsize=(FIG_W, FIG_H))

    plotted = 0
    used_labels = set()

    for f in csv_files:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"[跳过] 读取失败: {os.path.basename(f)} | {e}")
            continue

        y_col = pick_y_column(df.columns)
        if y_col is None:
            print(f"[跳过] {os.path.basename(f)} 未找到包含 '{Y_COL_KEY}' 的列。列名：{list(df.columns)}")
            continue

        # ===== 关键修复：x 默认强制用行号（0..N-1），避免误选到 0~0.7 的列 =====
        if FORCE_X_COL is None:
            x = np.arange(len(df))
            x_label = "Time step"
        else:
            if FORCE_X_COL not in df.columns:
                print(f"[跳过] {os.path.basename(f)} 不包含指定的 x 列 '{FORCE_X_COL}'。")
                continue
            x = pd.to_numeric(df[FORCE_X_COL], errors="coerce").to_numpy()
            # 防止x里有NaN导致乱连：用有效点
            x_label = "Time step"

        y = pd.to_numeric(df[y_col], errors="coerce").to_numpy()

        # 若 FORCE_X_COL 有 NaN，做掩码
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]

        label = legend_label_from_filename(f)
        if label in used_labels:
            label = f"{label} ({os.path.splitext(os.path.basename(f))[0]})"
        used_labels.add(label)

        plt.plot(x, y, linewidth=LINE_WIDTH, label=label)
        plotted += 1

    if plotted == 0:
        print("没有任何可绘制曲线（请检查 CSV 是否包含 total_cap 列）。")
        return

    plt.xlabel("Time step")
    plt.ylabel("total_cap (Mbps)")
    plt.grid(True, alpha=0.35)
    plt.legend(loc="upper right", frameon=True, fancybox=True, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"✅ 已输出图片：{OUT_PNG}")


if __name__ == "__main__":
    main()
