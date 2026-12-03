#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用 QPanda3 实现高斯玻色采样（GBS）的量子比特编码版

思路
----
GBS 的物理体系是连续变量光学（压缩态 + 线性光学网络 + 光子数探测），
量子比特计算机没有光子模式，所以先做「Fock 态 -> 量子比特」的编码：

    每个光学模式 <<==>> k 个量子比特，编码 d = 2^k 个 Fock 态 |0>, ..., |d-1>
    m 个模式      <<==>> N = m*k 个量子比特

三个物理元件对应三类量子门：

    1. 单模压缩算符 S(r) = exp[(r/2)(a^2 - a^dag^2)]
       -> 作用在 k 个比特上的 d x d 酉矩阵（Oracle 门）
    2. 线性光学干涉仪 U（m x m 酉矩阵）
       -> Givens 分解成 m(m-1)/2 个双模变换：U = g_1^dag g_2^dag ... g_N^dag D
       -> 每个 g 是作用在 2k 个比特上的 d^2 x d^2 酉矩阵
    3. 光子数探测
       -> 计算基测量，测量结果按位段解码回 (n_0, ..., n_{m-1})

位序约定（实测确认）
------------------
pyqpanda3 的 Oracle(qubits, matrix) 中 qubits[0] 是矩阵索引的**最低位**。
所以把模式 i 的 k 个比特按 [位0, 位1, ...] 排列时：
    全局索引   = n_0 + d*n_1 + ... + d^(m-1)*n_{m-1}   （小端）
    双模门索引 = n_i + d*n_j                          （模式 i 占低位）

注意
----
Oracle 属于指令流类指令，仅用于模拟器（CPUQVM），不能直接提交真机；
要上真机需先用 Transpiler 分解为原生门集。

依赖：pyqpanda3 >= 0.5.0、numpy、scipy
运行：python3 qpanda3_gaussian_boson_sampling.py            # 默认 m=3, k=2
      python3 qpanda3_gaussian_boson_sampling.py --k 3      # 9 比特，截断更小但更慢
"""

import argparse

import numpy as np
from scipy.linalg import expm, logm
from pyqpanda3.core import QCircuit, QProg, Oracle, CPUQVM, measure

SEED = 2025


# ============================================================
# 1. 玻色算符与门矩阵
# ============================================================
def annihilation(d):
    """截断 Fock 空间的湮灭算符 a（d x d），a|n+1> = sqrt(n+1)|n>"""
    a = np.zeros((d, d), dtype=complex)
    k = np.arange(d - 1)
    a[k, k + 1] = np.sqrt(k + 1)
    return a


def squeezing_matrix(r, d):
    """单模压缩算符 S(r) = exp[(r/2)(a^2 - a^dag^2)]

    生成元 (a^2 - a^dag^2) 严格反厄米，exp 之后严格酉（可通过 Oracle 的酉性校验）。
    """
    a = annihilation(d)
    ad = a.conj().T
    return expm(0.5 * r * (a @ a - ad @ ad))


def two_mode_matrix(g, d):
    """双模线性光学变换 g（2x2 酉）在 Fock 空间中的 d^2 x d^2 矩阵

    生成元 H = sum_{pq} h_pq A_p^dag A_q,  h = -i ln(g)

    基矢顺序与 Oracle 位序一致：|n_i, n_j> -> n_i + d * n_j
    （模式 i 占低位、模式 j 占高位）。
    """
    a = annihilation(d)
    eye = np.eye(d)
    A = [np.kron(eye, a), np.kron(a, eye)]     # A[0] 模式 i（低位），A[1] 模式 j（高位）
    Ad = [x.conj().T for x in A]

    h = -1j * logm(g)
    h = 0.5 * (h + h.conj().T)                 # 数值上强制厄米化
    assert np.allclose(expm(1j * h), g, atol=1e-9), "双模矩阵对数展开失败"

    H = np.zeros((d * d, d * d), dtype=complex)
    for p in range(2):
        for q in range(2):
            if abs(h[p, q]) > 1e-14:
                H += h[p, q] * (Ad[p] @ A[q])
    return expm(1j * H)


def givens_decomposition(U):
    """把 m x m 酉矩阵分解为双模变换序列

    反复左乘 2x2 酉块消去对角元以下的元素，剩余上三角酉矩阵必为对角阵：
        g_N ... g_1 U = D   =>   U = g_1^dag g_2^dag ... g_N^dag D

    返回 [(i, j, g), ...] 与对角矩阵 D；g 作用在模式 (i, j)，其第 0 维对应模式 i。
    """
    m = U.shape[0]
    M = U.astype(complex).copy()
    ops = []

    for col in range(m - 1):
        for row in range(m - 1, col, -1):
            a, b = M[col, col], M[row, col]
            norm = np.hypot(abs(a), abs(b))
            if norm < 1e-14:
                continue
            g = np.array([[np.conj(a) / norm, np.conj(b) / norm],
                          [-b / norm, a / norm]], dtype=complex)   # g @ [a, b]^T = [norm, 0]^T
            M[[col, row], :] = g @ M[[col, row], :]
            ops.append((col, row, g))

    D = M.copy()
    off = D - np.diag(np.diagonal(D))
    assert np.max(np.abs(off)) < 1e-10, f"Givens 分解残差过大：{np.max(np.abs(off)):.2e}"
    return ops, D


def haar_random_unitary(m, rng):
    """Haar 随机酉矩阵，模拟可编程干涉仪"""
    z = (rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    dg = np.diagonal(r)
    return q * (dg / np.abs(dg))


# ============================================================
# 2. 组装 QPanda3 线路
# ============================================================
def mode_qubits(mode, k):
    """模式 mode 占用的比特列表；第 j 个元素存放 Fock 数的第 j 位（LSB 在前）"""
    return [mode * k + j for j in range(k)]


def build_gbs_circuit(U, squeezing, m, k):
    """GBS 线路：真空 -> 各模式压缩 -> 对角相位 D -> Givens 双模门"""
    d = 2 ** k
    circuit = QCircuit(m * k)

    # 2.1 单模压缩（作用于不同模式，彼此对易，顺序无关）
    for i, r in enumerate(squeezing):
        circuit << Oracle(mode_qubits(i, k), squeezing_matrix(r, d))

    # 2.2 对角相位 D：按照 h=-i*ln(U)、U_op=exp(iH) 的约定，
    #     D_ii=exp(i*phi_i) 对应的态算符是 diag(exp(+i*phi_i*n))。
    #     D 必须作用在「已压缩」的态上——压缩态不是真空，此处会产生真实相对相位。
    ops, D = givens_decomposition(U)
    for i in range(m):
        phi = float(np.angle(D[i, i]))
        circuit << Oracle(mode_qubits(i, k), np.diag(np.exp(1j * phi * np.arange(d))))

    # 2.3 双模门：U = g_1^dag ... g_N^dag D，故先作用 g_N^dag，最后作用 g_1^dag
    for (i, j, g) in reversed(ops):
        circuit << Oracle(mode_qubits(i, k) + mode_qubits(j, k),
                          two_mode_matrix(g.conj().T, d))

    return circuit


# ============================================================
# 3. 解码：比特串 -> 光子数模式
# ============================================================
def decode_index(idx, m, k):
    """全局态矢量索引 -> (n_0, ..., n_{m-1})，小端：比特 q 权重 2^q"""
    d = 2 ** k
    return tuple((idx >> (i * k)) & (d - 1) for i in range(m))


def statevector_probabilities(sv, m, k):
    """态矢量 -> {光子数模式: 概率}"""
    probs = np.abs(np.asarray(sv)) ** 2
    probs = probs / probs.sum()
    out = {}
    for idx, p in enumerate(probs):
        if p < 1e-12:
            continue
        pat = decode_index(idx, m, k)
        out[pat] = out.get(pat, 0.0) + float(p)
    return out


def counts_probabilities(counts, m, k, shots):
    """测量计数 -> {光子数模式: 经验频率}"""
    out = {}
    for key, cnt in counts.items():
        idx = int(key, 2) if key else 0
        pat = decode_index(idx, m, k)
        out[pat] = out.get(pat, 0.0) + cnt / shots
    return out


# ============================================================
# 4. 经典参考实现（numpy，绕开 QPanda3，用于交叉验证）
# ============================================================
def apply_single_mode(psi, op, i, m, d):
    """把 d x d 单模算符作用到第 i 个模式（张量收缩，小端索引）"""
    t = psi.reshape((d,) * m)
    ax = m - 1 - i
    tt = np.moveaxis(t, ax, 0)                       # tt[n_in, ...]
    out = np.tensordot(op, tt, axes=([1], [0]))      # [n_out, ...]
    return np.moveaxis(out, 0, ax).reshape(-1)


def apply_two_mode(psi, Tm, i, j, m, d):
    """把 d^2 x d^2 双模算符作用到模式 (i, j)（索引约定 n_i + d*n_j）"""
    t = psi.reshape((d,) * m)
    ai, aj = m - 1 - i, m - 1 - j
    tt = np.moveaxis(t, (ai, aj), (0, 1))              # tt[n_i, n_j, ...]
    T = Tm.reshape(d, d, d, d)                         # 索引 n_i + d*n_j -> [n_j, n_i, n_j', n_i']
    out = np.tensordot(T, tt, axes=([3, 2], [0, 1]))   # 收缩 (n_i', n_j') -> [n_j, n_i, ...]
    return np.moveaxis(out, (0, 1), (aj, ai)).reshape(-1)


def reference_statevector(U, squeezing, m, k, scheme="split"):
    """numpy 参考演化，返回小端索引的态矢量

    scheme="split"  : 按与线路相同的门序列逐步演化（严格对照，应吻合到机器精度）
    scheme="global" : 对总生成元做一次大规模矩阵指数（另一种截断近似，仅作对比）
    """
    d = 2 ** k
    psi = np.zeros(d ** m, dtype=complex)
    psi[0] = 1.0

    for i, r in enumerate(squeezing):
        psi = apply_single_mode(psi, squeezing_matrix(r, d), i, m, d)

    if scheme == "split":
        ops, D = givens_decomposition(U)
        for i in range(m):
            phi = float(np.angle(D[i, i]))
            psi = apply_single_mode(psi, np.diag(np.exp(1j * phi * np.arange(d))), i, m, d)
        for (i, j, g) in reversed(ops):
            psi = apply_two_mode(psi, two_mode_matrix(g.conj().T, d), i, j, m, d)
        return psi

    # global：一次性指数化（小端嵌入：kron 因子按模式 m-1 ... 0 排列）
    a = annihilation(d)
    eye = np.eye(d)

    def embed(op, mode):
        factors = [eye] * m
        factors[mode] = op
        out = factors[m - 1]
        for f in factors[m - 2::-1]:
            out = np.kron(out, f)
        return out

    A = [embed(a, i) for i in range(m)]
    Ad = [x.conj().T for x in A]
    h = -1j * logm(U)
    h = 0.5 * (h + h.conj().T)
    H = np.zeros((d ** m, d ** m), dtype=complex)
    for p in range(m):
        for q in range(m):
            if abs(h[p, q]) > 1e-14:
                H += h[p, q] * (Ad[p] @ A[q])
    return expm(1j * H) @ psi


def mean_photons_truncated(squeezing, m, k):
    """截断空间内压缩态的精确平均光子数 <n>（用于说明截断损失）"""
    d = 2 ** k
    n_op = np.diag(np.arange(d)).astype(complex)
    total = 0.0
    for r in squeezing:
        v = squeezing_matrix(r, d)[:, 0]              # S|0>
        total += float(np.real(np.vdot(v, n_op @ v)))
    return total


# ============================================================
# 5. 结果可视化
# ============================================================
def plot_results(prob_exact, prob_shots, total_dist, path, m, k, squeezing):
    """画光子数模式分布与总光子数分布（图中文字统一英文）"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ranked = sorted(prob_exact.items(), key=lambda kv: -kv[1])[:14]
    labels = ["(" + ",".join(map(str, p)) + ")" for p, _ in ranked]
    xs = np.arange(len(ranked))
    axes[0].bar(xs - 0.2, [q * 100 for _, q in ranked], width=0.4,
                label="Exact (statevector)", color="#2b6cb0")
    axes[0].bar(xs + 0.2, [prob_shots.get(p, 0.0) * 100 for p, _ in ranked], width=0.4,
                label="Sampled", color="#ed8936")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("Probability (%)")
    axes[0].set_title(f"Photon-number patterns (m={m}, d={2 ** k})")
    axes[0].legend()

    ns = sorted(total_dist)
    axes[1].bar(ns, [total_dist[n] * 100 for n in ns], color="#38a169")
    axes[1].set_xlabel("Total photon number N")
    axes[1].set_ylabel("Probability (%)")
    axes[1].set_title("Total photon number distribution (only even N: parity conservation)")
    axes[1].set_xticks(ns)

    fig.suptitle("Gaussian Boson Sampling on QPanda3  (r = "
                 + ",".join(f"{x:.2f}" for x in squeezing) + ")", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"结果图已保存：{path}")


# ============================================================
# 6. 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="QPanda3 高斯玻色采样")
    ap.add_argument("--modes", type=int, default=3, help="光学模式数 m")
    ap.add_argument("--k", type=int, default=2, help="每模式编码比特数 k（d = 2^k）")
    ap.add_argument("--r", type=float, nargs="+", default=None, help="各模式压缩强度")
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--compare-global", action="store_true", help="附加对比整体指数化参考")
    ap.add_argument("--plot", metavar="PNG", default=None, help="把结果分布画成图并保存")
    args = ap.parse_args()

    m, k = args.modes, args.k
    d = 2 ** k
    n_qubits = m * k
    squeezing = np.array(args.r if args.r else [0.6] * m, dtype=float)
    if squeezing.size != m:
        raise SystemExit(f"压缩参数个数应等于模式数 {m}")
    rng = np.random.default_rng(SEED)

    print("=" * 68)
    print("QPanda3 高斯玻色采样（Fock 态 -> 量子比特编码）")
    print("=" * 68)
    print(f"模式数 m            : {m}")
    print(f"每模式比特数 k      : {k}   (每模式编码 d = {d} 个 Fock 态)")
    print(f"总量子比特数        : {n_qubits}   (态空间维度 {2 ** n_qubits})")
    print(f"压缩参数 r          : {np.round(squeezing, 3)}")
    print(f"平均光子数（理论）  : sum sinh^2(r_i) = {np.sum(np.sinh(squeezing) ** 2):.4f}")
    print(f"平均光子数（截断）  : {mean_photons_truncated(squeezing, m, k):.4f}"
          f"   <- 截断生成元模型中的压缩态平均光子数")
    print("-" * 68)

    U = haar_random_unitary(m, rng)
    ops, D = givens_decomposition(U)
    print(f"干涉仪酉性误差      : {np.max(np.abs(U @ U.conj().T - np.eye(m))):.2e}")
    print(f"Givens 双模门数     : {len(ops)}   (理论 m(m-1)/2 = {m * (m - 1) // 2})")
    print(f"对角残差酉性误差    : {np.max(np.abs(D.conj().T @ D - np.eye(m))):.2e}")
    print("-" * 68)

    circuit = build_gbs_circuit(U, squeezing, m, k)
    prog = QProg()
    prog << circuit
    for q in range(n_qubits):
        prog << measure(q, q)

    machine = CPUQVM()
    machine.run(prog, args.shots)
    result = machine.result()

    sv = np.asarray(result.get_state_vector())
    prob_exact = statevector_probabilities(sv, m, k)
    prob_shots = counts_probabilities(result.get_counts(), m, k, args.shots)

    ref_split = reference_statevector(U, squeezing, m, k, scheme="split")
    overlap = abs(np.vdot(ref_split, sv))
    print(f"[验证 1] 与分步 numpy 参考的态重叠 |<ref|psi>| = {overlap:.12f}")
    print(f"         （1 - 重叠^2 = {1 - overlap ** 2:.2e}，机器精度内一致）")

    if args.compare_global:
        ref_global = reference_statevector(U, squeezing, m, k, scheme="global")
        pg = statevector_probabilities(ref_global, m, k)
        keys = set(prob_exact) | set(pg)
        dev = max(abs(prob_exact.get(x, 0.0) - pg.get(x, 0.0)) for x in keys)
        print(f"[验证 2] 与整体指数化参考的最大概率偏差 = {dev:.2e}")
        print("         同一物理过程、两种截断求值路径的差异：截断后 rho 不是李代数同态，")
        print("         exp(i*rho(H)) != rho(exp(iH))。")
        print("         注意：该指标是两种截断方案之间的差异，不是与未截断分布的误差。")

    tv = 0.5 * sum(abs(prob_shots.get(x, 0.0) - prob_exact.get(x, 0.0))
                   for x in set(prob_shots) | set(prob_exact))
    print(f"[验证 3] 抽样 {args.shots} 次与精确分布的总变差距离 = {tv:.4f}")
    print("-" * 68)

    exp_total = sum(sum(p) * q for p, q in prob_exact.items())
    print(f"态矢量总平均光子数  : {exp_total:.4f}")
    print("-" * 68)

    print("光子数模式概率（态矢量精确值，按概率降序前 10）：")
    ranked = sorted(prob_exact.items(), key=lambda kv: kv[1], reverse=True)[:10]
    for pat, p in ranked:
        cnt = prob_shots.get(pat, 0.0) * args.shots
        bar = "#" * int(40 * p / ranked[0][1])
        print(f"   n={str(pat):>12s}  P={p * 100:6.2f}%  (采样 {cnt:6.0f}) |{bar}")

    print("-" * 68)
    print("总光子数分布（态矢量）：")
    total_dist = {}
    for pat, p in prob_exact.items():
        total_dist[sum(pat)] = total_dist.get(sum(pat), 0.0) + p
    peak = max(total_dist.values())
    for n in sorted(total_dist):
        bar = "#" * int(46 * total_dist[n] / peak)
        print(f"   N={n:>2d} : {total_dist[n] * 100:6.2f}% |{bar}")

    print("-" * 68)
    print("玻色聚束：给定总光子数 N 时，所有光子位于同一模式的条件概率")
    max_total = m * (d - 1)
    # 不输出因单模式截断而恒为零的同模式事件，例如 d=4 时的 N=4。
    max_bunch_photons = min(max_total, 4, d - 1)
    for n_ph in range(2, max_bunch_photons + 1, 2):
        # 必须同时限定总光子数 N，避免把 (2,2,0)、(2,2,2) 等高阶事件混入 N=2。
        p_total = sum(
            p for pat, p in prob_exact.items()
            if sum(pat) == n_ph
        )
        p_same_mode = sum(
            p for pat, p in prob_exact.items()
            if sum(pat) == n_ph and max(pat) == n_ph
        )
        if p_total <= 1e-15:
            continue
        # 与经典可分辨粒子的 1/m^(N-1) 比较时，必须使用条件概率。
        p_bunch = p_same_mode / p_total
        p_classical = m * (1.0 / m) ** n_ph
        print(f"   N={n_ph}: P(同模式|N) 量子 {p_bunch * 100:6.2f}%  "
              f"(经典可分辨粒子 {p_classical * 100:5.2f}%)")

    print("=" * 68)
    print("NumPy 附加抽样示例（从态矢量精确分布抽取，不是 CPUQVM 前 15 个 shots）：")
    pats = [p for p, _ in sorted(prob_exact.items(), key=lambda kv: -kv[1])]
    probs = np.array([prob_exact[p] for p in pats])
    draws = rng.choice(len(pats), size=15, p=probs / probs.sum())
    print("   " + "  ".join(str(pats[i]) for i in draws))
    print("=" * 68)

    if args.plot:
        plot_results(prob_exact, prob_shots, total_dist, args.plot, m, k, squeezing)

    return prob_exact


if __name__ == "__main__":
    main()
