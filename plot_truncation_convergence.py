#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""绘制 Fock 截断维度 d=4、8 的两类已复现实验指标。

注意：
1. 左图是“分步门演化”与“整体生成元指数化”两种截断方案之间的
   最大绝对概率差，不是与未截断 GBS 分布之间的误差。
2. 右图是截断模型的态矢量平均光子数与未截断理论值的比较。
3. 两个截断维度只能说明从 d=4 到 d=8 时指标下降，不能据此断言
   整体序列单调收敛或服从指数收敛律。
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_truncation_convergence(output="truncation_convergence.png"):
    d_values = np.array([4, 8])
    max_probability_deviation = np.array([1.16e-2, 6.39e-4])
    mean_photons = np.array([
        1.0167353636657706,
        1.2034388000196499,
    ])
    theory_mean = 1.2159833509865619

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].semilogy(
        d_values,
        max_probability_deviation,
        "o-",
        linewidth=2,
        markersize=7,
        color="#2b6cb0",
    )
    for d, error in zip(d_values, max_probability_deviation):
        axes[0].annotate(
            f"{error:.2e}",
            (d, error),
            xytext=(7, 7),
            textcoords="offset points",
        )
    axes[0].set_xticks(d_values)
    axes[0].set_xlabel("Fock cutoff d")
    axes[0].set_ylabel("Maximum absolute probability deviation")
    axes[0].set_title("Difference between two truncated schemes")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.4)

    axes[1].plot(
        d_values,
        mean_photons,
        "o-",
        linewidth=2,
        markersize=7,
        color="#38a169",
        label="Truncated statevector",
    )
    axes[1].axhline(
        theory_mean,
        linestyle="--",
        color="#c53030",
        label="Untruncated theory",
    )
    for d, mean in zip(d_values, mean_photons):
        deficit = (theory_mean - mean) / theory_mean * 100
        axes[1].annotate(
            f"{mean:.4f}\n(-{deficit:.2f}%)",
            (d, mean),
            xytext=(7, -24),
            textcoords="offset points",
        )
    axes[1].set_xticks(d_values)
    axes[1].set_xlabel("Fock cutoff d")
    axes[1].set_ylabel("Mean total photon number")
    axes[1].set_title("Mean photon number versus theory")
    axes[1].set_ylim(0.98, 1.24)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)

    reduction = max_probability_deviation[0] / max_probability_deviation[-1]
    print(f"结果图已保存：{output}")
    print(f"d=4 到 d=8，方案间最大概率差下降约 {reduction:.2f} 倍。")
    for d, mean in zip(d_values, mean_photons):
        deficit = (theory_mean - mean) / theory_mean * 100
        print(f"d={d}: 平均光子数={mean:.7f}，相对理论值低 {deficit:.2f}%")


if __name__ == "__main__":
    plot_truncation_convergence()
