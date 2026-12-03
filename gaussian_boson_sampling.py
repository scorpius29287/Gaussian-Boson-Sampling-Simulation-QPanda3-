#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高斯玻色采样（Gaussian Boson Sampling, GBS）的经典模拟实现

物理流程：
    真空态 |0...0>
        --(m 个单模压缩算符 S(r_i))-->  压缩态
        --(m 模线性光学干涉仪 U)-->     输出态 |psi>
        --(光子数分辨 / 阈值探测)-->    采样得到光子数模式 n = (n_1, ..., n_m)

原理说明：
    GBS 属于连续变量（CV）光学体系，量子比特框架（如 PyQPanda3）不直接描述
    光子数态与压缩态，因此这里用「Fock 空间截断 + 矩阵指数」自包含地实现。

    单模压缩算符：  S(r) = exp[ (r/2)(a^2 - a^dag^2) ]
    线性光学算符：  U_op = exp( i * sum_ij h_ij a_i^dag a_j ),  其中 h = -i * ln(U)
                    （自检：exp(i*h) 必须还原出 U 本身）

    截断误差：每个模式只保留 Fock 态 |0>, ..., |d-1>。
    压缩态平均光子数为 sinh^2(r)，需保证 d 远大于该值，否则光子数分布被截短。
"""

import numpy as np
from scipy.linalg import logm, expm
from scipy.sparse import csr_matrix, identity, kron
from scipy.sparse.linalg import expm_multiply

# ============================================================
# 1. 实验参数
# ============================================================
N_MODES = 3                              # 模式数 m
FOCK_CUTOFF = 18                         # 每个模式保留 0 ~ d-1 个光子，d = FOCK_CUTOFF
SQUEEZING = np.array([0.8, 0.8, 0.8])    # 每个模式的压缩参数 r_i
N_SAMPLES = 100000                       # 采样次数
SEED = 2025

DIM = FOCK_CUTOFF ** N_MODES             # 截断后希尔伯特空间维度 d^m


# ============================================================
# 2. 构造玻色算符（截断 Fock 空间）
# ============================================================
def single_mode_operators(d):
    """单模湮灭算符 a 与产生算符 a^dag（d x d 截断矩阵）"""
    a = np.zeros((d, d), dtype=complex)
    k = np.arange(d - 1)
    a[k, k + 1] = np.sqrt(k + 1)         # a|k+1> = sqrt(k+1)|k>
    return a, a.conj().T


def build_multimode_operators(m, d):
    """把单模算符嵌入到 m 模张量积空间（mode 0 是最左边的因子）"""
    a_single, ad_single = single_mode_operators(d)
    a_csr, ad_csr = csr_matrix(a_single), csr_matrix(ad_single)

    def embed(op, mode):
        factors = [identity(d, dtype=complex, format="csr")] * m
        factors[mode] = op
        out = factors[0]
        for f in factors[1:]:
            out = kron(out, f, format="csr")
        return out

    return [embed(a_csr, i) for i in range(m)], [embed(ad_csr, i) for i in range(m)]


# ============================================================
# 3. 高斯操作：压缩 + 线性光学
# ============================================================
def apply_squeezing(psi, squeezing, m, d):
    """逐模式施加压缩算符。

    压缩算符只作用在单个模式上，所以在 d x d 的子空间里做精确矩阵指数即可，
    无需在 d^m 维全空间做。这里的“精确”指对截断生成元做数值矩阵指数；
    截断模型与未截断物理过程之间的差异仍需通过收敛性或解析公式评估。
    """
    a_single, ad_single = single_mode_operators(d)
    tensor = psi.reshape((d,) * m)
    for i, r in enumerate(squeezing):
        gen = 0.5 * r * (a_single @ a_single - ad_single @ ad_single)
        S = expm(gen)                              # 单模压缩算符矩阵
        out = np.tensordot(S, tensor, axes=([1], [i]))
        tensor = np.moveaxis(out, 0, i)
    return tensor.reshape(d ** m)


def linear_optics_generator(U, a, ad, m):
    """线性光学算符的生成元 i * sum_ij h_ij a_i^dag a_j，其中 h = -i ln(U)"""
    h = -1j * logm(U)
    h = 0.5 * (h + h.conj().T)          # 数值上强制厄米化

    # 自检：exp(i h) 必须还原出 U，否则模式算符的指数化无意义
    err = np.max(np.abs(expm(1j * h) - U))
    assert err < 1e-8, f"矩阵对数展开失败，误差 {err:.2e}"

    D = a[0].shape[0]
    H = csr_matrix((D, D), dtype=complex)
    for i in range(m):
        for j in range(m):
            if abs(h[i, j]) > 1e-14:
                H = H + h[i, j] * (ad[i] @ a[j])
    return 1j * H


def haar_random_unitary(m, rng):
    """生成 m x m 的 Haar 随机酉矩阵（模拟可编程干涉仪）"""
    z = (rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    dg = np.diagonal(r)
    return q * (dg / np.abs(dg))


# ============================================================
# 4. 主流程：制备 -> 演化 -> 采样
# ============================================================
def run_gbs(m=N_MODES, d=FOCK_CUTOFF, squeezing=SQUEEZING, n_samples=N_SAMPLES, seed=SEED):
    rng = np.random.default_rng(seed)

    # 4.1 真空态
    psi = np.zeros(d ** m, dtype=complex)
    psi[0] = 1.0

    # 4.2 各模式独立压缩
    psi = apply_squeezing(psi, squeezing, m, d)

    # 4.3 线性光学干涉仪（随机酉矩阵），用 Krylov 子空间方法作用指数算符
    a, ad = build_multimode_operators(m, d)
    U = haar_random_unitary(m, rng)
    gen = linear_optics_generator(U, a, ad, m)
    psi = expm_multiply(gen, psi)

    # 4.4 浮点再归一化。截断生成元的指数在截断空间内是酉矩阵，
    # 因而范数平方理论上为 1；它不能用于衡量截断误差。
    norm_squared = np.vdot(psi, psi).real
    psi = psi / np.sqrt(norm_squared)

    # 4.5 从 |psi|^2 直接抽样：截断空间里所有模式组合可枚举
    probs = np.abs(psi) ** 2
    probs = probs / probs.sum()
    idx = rng.choice(d ** m, size=n_samples, p=probs)
    patterns = np.array(np.unravel_index(idx, (d,) * m)).T

    return psi, U, patterns, norm_squared


# ============================================================
# 5. 结果统计与可视化
# ============================================================
def summarize(psi, patterns, m, d, squeezing):
    total = patterns.sum(axis=1)
    theory_photons = float(np.sum(np.sinh(squeezing) ** 2))

    print("=" * 64)
    print("高斯玻色采样 (GBS) 模拟结果")
    print("=" * 64)
    print(f"模式数 m              : {m}")
    print(f"Fock 截断 d           : {d}   (希尔伯特空间维度 {d ** m})")
    print(f"压缩参数 r            : {np.round(squeezing, 3)}")
    print(f"   理论总平均光子数    : sum sinh^2(r_i)      = {theory_photons:.4f}")
    # 从 |psi|^2 直接算出「截断模型的态矢量精确期望」，用来区分截断误差与抽样涨落
    nvec = np.array(np.unravel_index(np.arange(d ** m), (d,) * m))
    p_exact = np.abs(psi) ** 2
    p_exact = p_exact / p_exact.sum()
    exact_total = float(p_exact @ nvec.sum(axis=0))
    stderr = float(total.std(ddof=1) / np.sqrt(len(total))) if len(total) > 1 else 0.0
    print(f"   模拟总平均光子数    : {total.mean():.4f} ± {stderr:.4f}  (抽样标准误)")
    print(f"   态矢量期望总光子数    : {exact_total:.4f}   (截断后的精确值，二者应一致)")
    print(f"   模拟单模平均光子数  : {patterns.mean(axis=0).round(4)}")
    print(f"样本数                : {len(patterns)}")
    print("-" * 64)

    print("总光子数分布 P(N)（压缩态只含偶数光子，故奇数 N 概率为 0）:")
    values, counts = np.unique(total, return_counts=True)
    for v, c in zip(values, counts):
        bar = "#" * int(56 * c / counts.max())
        print(f"   N={v:>2d} : {c / len(total) * 100:5.2f}% |{bar}")

    print("-" * 64)
    flat = patterns @ (d ** np.arange(m - 1, -1, -1))
    vals, cnts = np.unique(flat, return_counts=True)
    order = np.argsort(cnts)[::-1][:8]
    print("最常出现的探测模式 n = (n_0, ..., n_{m-1})：")
    for o in order:
        pat = tuple(int(x) for x in patterns[np.where(flat == vals[o])[0][0]])
        print(f"   {str(pat):>14s}   概率 {cnts[o] / len(total) * 100:5.2f}%")

    print("-" * 64)
    binary = (patterns > 0).astype(int)
    bflat = binary @ (2 ** np.arange(m - 1, -1, -1))
    bvals, bcnts = np.unique(bflat, return_counts=True)
    print("阈值探测 click pattern 分布（只看有/无光子，概率 > 1%）：")
    for v, c in zip(bvals, bcnts):
        p = c / len(total)
        if p > 0.01:
            bits = tuple(int(x) for x in binary[np.where(bflat == v)[0][0]])
            print(f"   {str(bits):>12s}   概率 {p * 100:5.2f}%")
    print("=" * 64)

    # 作图（图中文字统一使用英文，避免字体缺字）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].bar(values, counts / len(total), color="#2C7FB8", edgecolor="white")
        axes[0].set_xlabel("Total photon number N")
        axes[0].set_ylabel("Probability")
        axes[0].set_title("GBS: photon-number distribution")

        pflat = np.bincount(flat, minlength=d ** m) / len(total)
        order = np.argsort(pflat)[::-1][:10]
        labels = [str(tuple(int(x) for x in np.unravel_index(o, (d,) * m))) for o in order]
        axes[1].bar(range(len(order)), pflat[order], color="#E07B39", edgecolor="white")
        axes[1].set_xticks(range(len(order)))
        axes[1].set_xticklabels(labels, rotation=60, fontsize=8)
        axes[1].set_xlabel("Output pattern (n_0 n_1 n_2)")
        axes[1].set_ylabel("Empirical probability")
        axes[1].set_title("GBS: top-10 output patterns")

        plt.tight_layout()
        plt.savefig("gbs_result.png", dpi=150)
        print("结果图已保存：gbs_result.png")
    except Exception as exc:
        print(f"（作图跳过：{exc}）")

    return total


if __name__ == "__main__":
    psi, U, patterns, norm = run_gbs()
    print(f"\n[自检] 干涉仪 U 的酉性误差        : {np.max(np.abs(U @ U.conj().T - np.eye(N_MODES))):.2e}")
    print(f"[自检] 归一化前态矢量范数平方  : {norm:.6f}   (酉性自检，不用于衡量截断误差)\n")
    summarize(psi, patterns, N_MODES, FOCK_CUTOFF, SQUEEZING)
