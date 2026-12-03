#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from functools import lru_cache
from math import factorial

import numpy as np

from gaussian_boson_sampling import (
    FOCK_CUTOFF,
    N_MODES,
    SQUEEZING,
    run_gbs,
)


def hafnian(matrix):
    """
    递归计算复对称矩阵的 Hafnian。

    空矩阵的 Hafnian 定义为 1；
    奇数阶矩阵不存在完美匹配，因此返回 0。
    """
    A = np.asarray(matrix, dtype=complex)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Hafnian 的输入必须是方阵")

    # 必须是普通对称 A=A.T，而不是厄米共轭对称
    if not np.allclose(A, A.T, atol=1e-12):
        raise ValueError("Hafnian 的输入必须是对称矩阵")

    @lru_cache(maxsize=None)
    def solve(a):
        n = len(a)

        if n == 0:
            return 1.0 + 0.0j

        if n % 2:
            return 0.0 + 0.0j

        total = 0.0 + 0.0j

        # 固定第 0 个指标，枚举与它配对的指标 j
        for j in range(1, n):
            remaining = tuple(
                k for k in range(1, n)
                if k != j
            )

            submatrix = tuple(
                tuple(a[i][k] for k in remaining)
                for i in remaining
            )

            total += a[0][j] * solve(submatrix)

        return total

    packed = tuple(tuple(row) for row in A)
    return solve(packed)


def hafnian_probability(B, pattern, squeezing):
    """
    计算纯态、无损耗 GBS 的输出概率：

        P(n) = P(0) * |Haf(B_n)|^2 / prod_i(n_i!)

    其中 B_n 通过重复 B 的行列构造：
    第 i 个模式有 n_i 个光子，就重复第 i 行、列 n_i 次。
    """
    pattern = tuple(int(n) for n in pattern)

    # 压缩真空与被动线性光学保持总光子数宇称
    if sum(pattern) % 2:
        return 0.0

    repeated_modes = np.repeat(
        np.arange(len(pattern)),
        pattern,
    )

    B_n = B[np.ix_(repeated_modes, repeated_modes)]

    # 多模压缩真空的零光子概率
    vacuum_probability = float(
        np.prod(1.0 / np.cosh(squeezing))
    )

    denominator = np.prod([
        factorial(n) for n in pattern
    ])

    probability = (
        vacuum_probability
        * abs(hafnian(B_n)) ** 2
        / denominator
    )

    return float(probability)


def main():
    m = N_MODES
    d = FOCK_CUTOFF
    squeezing = np.asarray(SQUEEZING, dtype=float)

    if m != 3:
        raise ValueError("以下测试模式列表针对 m=3")

    # 只需要态矢量，不必再进行 100000 次抽样
    psi, U, _, _ = run_gbs(n_samples=1)

    # 与附录 A 的压缩算符约定对应：
    # S(r)=exp[r(a^2-a†^2)/2]，因此这里是 -tanh(r)。
    #
    # 最后一个因子必须是普通转置 U.T，
    # 不能写成 U.conj().T。
    B = (
        U
        @ np.diag(-np.tanh(squeezing))
        @ U.T
    )

    # 原文用于对照的 14 个输出模式
    patterns_to_check = [
        (0, 0, 0),

        (2, 0, 0),
        (0, 2, 0),
        (0, 0, 2),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),

        (4, 0, 0),
        (0, 4, 0),
        (0, 0, 4),
        (2, 2, 0),
        (2, 0, 2),
        (0, 2, 2),
        (3, 1, 0),
    ]

    state_probabilities = np.abs(psi) ** 2
    state_probabilities /= state_probabilities.sum()

    rows = []

    print(
        f"{'n':>12} {'N':>3} "
        f"{'P_Haf':>14} {'P_state':>14} {'Haf/state':>12}"
    )
    print("-" * 62)

    for pattern in patterns_to_check:
        flat_index = np.ravel_multi_index(
            pattern,
            (d,) * m,
        )

        p_state = float(state_probabilities[flat_index])
        p_haf = hafnian_probability(
            B,
            pattern,
            squeezing,
        )

        ratio = (
            p_haf / p_state
            if p_state > 1e-15
            else np.nan
        )

        rows.append({
            "pattern": pattern,
            "N": sum(pattern),
            "p_haf": p_haf,
            "p_state": p_state,
            "ratio": ratio,
        })

        print(
            f"{str(pattern):>12} "
            f"{sum(pattern):3d} "
            f"{p_haf:14.6e} "
            f"{p_state:14.6e} "
            f"{ratio:12.6f}"
        )

    finite_ratios = np.array([
        row["ratio"]
        for row in rows
        if np.isfinite(row["ratio"])
    ])

    max_relative_deviation = np.max(
        np.abs(finite_ratios - 1.0)
    )

    print("-" * 62)
    print(
        "最大 |Haf/state - 1| = "
        f"{max_relative_deviation:.3e}"
    )

    # 按总光子数分组检查是否存在系统性漂移
    for total_photons in (0, 2, 4):
        group = np.array([
            row["ratio"]
            for row in rows
            if row["N"] == total_photons
        ])

        print(
            f"N={total_photons}: "
            f"ratio mean={group.mean():.6f}, "
            f"std={group.std():.3e}"
        )

    if max_relative_deviation < 1e-3:
        print("验证通过：上述 14 个低光子数切片在 1e-3 量级内一致。")
        print("注意：该结果针对实现 A，不构成对实现 B 全分布的独立验证。")
    else:
        print("验证未通过：请检查 B 的构造、行列重复、阶乘归一化和截断差异。")


if __name__ == "__main__":
    main()