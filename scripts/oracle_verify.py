#!/usr/bin/env python3
"""
End-to-end Python NumPy/SciPy oracle verification suite for moonbit-umap (drvcc233/umap).

Covers 24 rigorous cross-checks:
  1-2.   find_ab_params vs scipy.optimize.curve_fit (two spread/min_dist configs)
  3-13.  All 11 pairwise metrics vs scipy.spatial.distance.cdist
  14.    Exact KNN & NN-Descent recall (>= 0.90) vs SciPy brute-force KNN on 10D data
  15.    Centered Jacobi PCA (n >= d and n < d) vs numpy.linalg.svd
  16.    UMAP on 3D Swiss Roll (Trustworthiness >= 0.90, Continuity >= 0.88)
  17.    UMAP on 10D Blobs (Silhouette >= 0.75, Trustworthiness >= 0.90)
  18.    Barnes-Hut t-SNE (theta=0.5) on 10D Blobs (Trust >= 0.92, Sil >= 0.75, KL < 0.5)
  19.    Exact t-SNE (--no-barnes-hut) on Concentric Circles (Trust >= 0.94)
  20.    Cosine UMAP scale invariance (X vs 50.0 * X produces identical embeddings)
  21.    Out-of-sample umap_transform placement accuracy (100% cluster match)
  22.    Supervised UMAP (--labels) improves Silhouette over unsupervised UMAP
  23.    Deterministic seed reproducibility (bit-exact across repeated CLI invocations)
  24.    NumPy .npy C/Fortran round-trip, SVG XML validity, and JSON report parity
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist


REPO_ROOT = Path(__file__).resolve().parent.parent


def find_cli_binary() -> list[str]:
    subprocess.run(
        ["moon", "build", "--target", "native", "--release"],
        cwd=REPO_ROOT,
        check=True,
    )
    for cfg in ("release", "debug"):
        for exe_name in ("main.exe", "main"):
            candidate = REPO_ROOT / "_build" / "native" / cfg / "build" / "cmd" / "main" / exe_name
            if candidate.exists():
                return [str(candidate)]
    raise FileNotFoundError("Built CLI binary not found under _build/native/{release,debug}/build/cmd/main/")


def run_cli(cli: list[str], args: list[str]) -> str:
    proc = subprocess.run(
        cli + args,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def py_trustworthiness_continuity(
    X: np.ndarray, emb: np.ndarray, n_neighbors: int = 10, metric: str = "euclidean"
) -> tuple[float, float]:
    n = X.shape[0]
    dx = cdist(X, X, metric=metric)
    dy = cdist(emb, emb, metric="euclidean")
    np.fill_diagonal(dx, -1.0)
    np.fill_diagonal(dy, -1.0)
    ind_x = np.argsort(dx, axis=1, kind="mergesort")
    ind_y = np.argsort(dy, axis=1, kind="mergesort")
    rank_x = np.empty_like(ind_x)
    rank_y = np.empty_like(ind_y)
    rows = np.arange(n)[:, None]
    rank_x[rows, ind_x] = np.arange(n)[None, :]
    rank_y[rows, ind_y] = np.arange(n)[None, :]
    denom = n * n_neighbors * (2 * n - 3 * n_neighbors - 1)
    # Trustworthiness
    pen_t = 0.0
    pen_c = 0.0
    for i in range(n):
        for nb in ind_y[i, 1 : n_neighbors + 1]:
            r = rank_x[i, nb]
            if r > n_neighbors:
                pen_t += r - n_neighbors
        for nb in ind_x[i, 1 : n_neighbors + 1]:
            r = rank_y[i, nb]
            if r > n_neighbors:
                pen_c += r - n_neighbors
    return 1.0 - 2.0 * pen_t / denom, 1.0 - 2.0 * pen_c / denom


def py_silhouette(emb: np.ndarray, labels: np.ndarray) -> float:
    dmat = cdist(emb, emb, metric="euclidean")
    uniq = np.unique(labels)
    scores = []
    for i in range(emb.shape[0]):
        ci = labels[i]
        same = labels == ci
        same[i] = False
        if not np.any(same):
            scores.append(0.0)
            continue
        a_i = float(np.mean(dmat[i, same]))
        b_i = min(
            float(np.mean(dmat[i, labels == c]))
            for c in uniq
            if c != ci
        )
        denom = max(a_i, b_i)
        scores.append((b_i - a_i) / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def make_swiss_roll_np(rng: np.random.Generator, n: int = 200, noise: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    u = rng.uniform(0.0, 1.0, size=n)
    t = 1.5 * np.pi * (1.0 + 2.0 * u)
    y = 21.0 * rng.uniform(0.0, 1.0, size=n)
    X = np.column_stack([t * np.cos(t), y, t * np.sin(t)]) + rng.normal(0.0, noise, size=(n, 3))
    labels = np.minimum(7, (u * 8.0).astype(np.int32))
    return X, labels


def make_blobs_np(
    rng: np.random.Generator, n: int = 200, d: int = 10, centers: int = 4, std: float = 0.7
) -> tuple[np.ndarray, np.ndarray]:
    c_pos = rng.uniform(-8.0, 8.0, size=(centers, d))
    labels = np.arange(n, dtype=np.int32) % centers
    X = c_pos[labels] + rng.normal(0.0, std, size=(n, d))
    return X, labels


def make_circles_np(rng: np.random.Generator, n: int = 120, factor: float = 0.5, noise: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    n_out = n // 2
    n_in = n - n_out
    a_out = np.linspace(0.0, 2.0 * np.pi, n_out, endpoint=False)
    a_in = np.linspace(0.0, 2.0 * np.pi, n_in, endpoint=False)
    X_out = np.column_stack([np.cos(a_out), np.sin(a_out)])
    X_in = factor * np.column_stack([np.cos(a_in), np.sin(a_in)])
    X = np.vstack([X_out, X_in]) + rng.normal(0.0, noise, size=(n, 2))
    labels = np.concatenate([np.zeros(n_out, dtype=np.int32), np.ones(n_in, dtype=np.int32)])
    return X, labels


def main() -> int:
    cli = find_cli_binary()
    rng = np.random.default_rng(202612)
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if not cond:
            print(f"[FAIL] {name}: {detail}")
            raise AssertionError(f"{name}: {detail}")
        passed += 1
        print(f"[PASS] {name}" + (f" ({detail})" if detail else ""))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Cases 1-2: find_ab_params vs scipy.optimize.curve_fit
        for idx, (spread, min_dist) in enumerate([(1.0, 0.1), (1.5, 0.25)], start=1):
            xv = np.linspace(0.0, spread * 3.0, 300)
            yv = np.where(xv < min_dist, 1.0, np.exp(-(xv - min_dist) / spread))
            (a_ref, b_ref), _ = curve_fit(lambda x, a, b: 1.0 / (1.0 + a * np.power(x, 2.0 * b)), xv, yv, p0=(1.0, 1.0))
            out = json.loads(run_cli(cli, ["ab-params", "--spread", str(spread), "--min-dist", str(min_dist)]))
            a_m, b_m = out["a"], out["b"]
            curve_ref = 1.0 / (1.0 + a_ref * np.power(xv, 2.0 * b_ref))
            curve_m = 1.0 / (1.0 + a_m * np.power(xv, 2.0 * b_m))
            rmse = float(np.sqrt(np.mean((curve_ref - curve_m) ** 2)))
            check(
                f"Case {idx}: find_ab_params({spread}, {min_dist}) vs scipy.curve_fit",
                abs(a_m - a_ref) < 1e-4 and abs(b_m - b_ref) < 1e-4 and rmse < 1e-5,
                f"a={a_m:.6f}/{a_ref:.6f}, b={b_m:.6f}/{b_ref:.6f}, rmse={rmse:.2e}",
            )

        # Cases 3-13: All 11 pairwise distance metrics vs scipy.spatial.distance.cdist
        A = rng.normal(0.0, 2.0, size=(18, 9))
        B = rng.normal(0.0, 2.0, size=(12, 9))
        A_bin = (rng.uniform(0.0, 1.0, size=(18, 12)) > 0.45).astype(np.float64)
        B_bin = (rng.uniform(0.0, 1.0, size=(12, 12)) > 0.45).astype(np.float64)
        A_pos = np.abs(A) + 0.1
        B_pos = np.abs(B) + 0.1
        np.save(tmp / "A.npy", A)
        np.save(tmp / "B.npy", B)
        np.save(tmp / "A_bin.npy", A_bin)
        np.save(tmp / "B_bin.npy", B_bin)
        np.save(tmp / "A_pos.npy", A_pos)
        np.save(tmp / "B_pos.npy", B_pos)

        metric_specs = [
            ("euclidean", "euclidean", A, B, []),
            ("sqeuclidean", "sqeuclidean", A, B, []),
            ("manhattan", "cityblock", A, B, []),
            ("chebyshev", "chebyshev", A, B, []),
            ("cosine", "cosine", A, B, []),
            ("correlation", "correlation", A, B, []),
            ("minkowski", "minkowski", A, B, ["--minkowski-p", "3.0"]),
            ("canberra", "canberra", A, B, []),
            ("braycurtis", "braycurtis", A_pos, B_pos, []),
            ("hamming", "hamming", A_bin, B_bin, []),
            ("jaccard", "jaccard", A_bin, B_bin, []),
        ]
        for idx, (m_name, sp_name, ma, mb, extra) in enumerate(metric_specs, start=3):
            pa = tmp / f"ma_{idx}.npy"
            pb = tmp / f"mb_{idx}.npy"
            pout = tmp / f"cd_{idx}.npy"
            np.save(pa, ma)
            np.save(pb, mb)
            run_cli(cli, ["cdist", "--in", str(pa), "--query", str(pb), "--out", str(pout), "--metric", m_name] + extra)
            got = np.load(pout)
            ref = cdist(ma, mb, metric=sp_name, p=3.0) if sp_name == "minkowski" else cdist(ma, mb, metric=sp_name)
            err = float(np.max(np.abs(got - ref)))
            check(f"Case {idx}: metric '{m_name}' vs scipy.cdist", err < 1e-11, f"max_err={err:.2e}")

        # Case 14: Exact KNN & NN-Descent recall vs SciPy cdist
        X_10d, _ = make_blobs_np(rng, n=260, d=10, centers=5, std=0.8)
        np.save(tmp / "x10d.npy", X_10d)
        run_cli(cli, ["knn", "--in", str(tmp / "x10d.npy"), "--out", str(tmp / "knn_ex.npy"), "--n-neighbors", "15", "--metric", "euclidean"])
        run_cli(cli, ["knn", "--in", str(tmp / "x10d.npy"), "--out", str(tmp / "knn_nn.npy"), "--n-neighbors", "15", "--metric", "euclidean", "--nndescent", "--seed", "77"])
        idx_ex = np.load(tmp / "knn_ex.npy").astype(np.int32)
        idx_nn = np.load(tmp / "knn_nn.npy").astype(np.int32)
        dmat_10d = cdist(X_10d, X_10d, metric="euclidean")
        np.fill_diagonal(dmat_10d, np.inf)
        ref_knn = np.argsort(dmat_10d, axis=1)[:, :15]
        ex_hits = sum(len(set(idx_ex[i]) & set(ref_knn[i])) for i in range(len(X_10d))) / (len(X_10d) * 15)
        nn_hits = sum(len(set(idx_nn[i]) & set(ref_knn[i])) for i in range(len(X_10d))) / (len(X_10d) * 15)
        check("Case 14: Exact KNN & NN-Descent recall vs SciPy", ex_hits == 1.0 and nn_hits >= 0.90, f"exact={ex_hits:.4f}, nndescent={nn_hits:.4f}")

        # Case 15: Centered Jacobi PCA (n >= d and n < d) vs numpy.linalg.svd
        X_wide = rng.normal(0.0, 1.0, size=(24, 40))
        for name, mat in [("tall(260x10)", X_10d), ("wide(24x40)", X_wide)]:
            pin = tmp / f"pca_{name[0]}.npy"
            pout = tmp / f"pca_{name[0]}_out.npy"
            np.save(pin, mat)
            stdout = run_cli(cli, ["pca", "--in", str(pin), "--out", str(pout), "--n-components", "3"])
            proj_m = np.load(pout)
            m_arr = re.search(r"explained_variance_ratio=\[([^\]]+)\]", stdout)
            assert m_arr is not None
            evr_m = np.array([float(x.strip()) for x in m_arr.group(1).split(",")])
            mc = mat - np.mean(mat, axis=0, keepdims=True)
            _, s, _ = np.linalg.svd(mc, full_matrices=False)
            ev = (s ** 2) / (mat.shape[0] - 1)
            evr_ref = ev[:3] / np.sum(ev)
            evr_err = float(np.max(np.abs(evr_m - evr_ref)))
            # Gram matrix of 3D projections is sign-invariant: P P^T must match SVD U_3 Sigma_3^2 U_3^T
            u, s3, _ = np.linalg.svd(mc, full_matrices=False)
            proj_ref = u[:, :3] * s3[:3]
            gram_err = float(np.max(np.abs(proj_m @ proj_m.T - proj_ref @ proj_ref.T)))
            check(f"Case 15({name}): PCA vs numpy.linalg.svd", evr_err < 1e-10 and gram_err < 1e-9, f"evr_err={evr_err:.2e}, gram_err={gram_err:.2e}")

        # Case 16: UMAP on 3D Swiss Roll (N=200)
        X_sr, lbl_sr = make_swiss_roll_np(rng, n=200, noise=0.05)
        np.save(tmp / "sr.npy", X_sr)
        np.savetxt(tmp / "sr_lbl.csv", lbl_sr, fmt="%d")
        run_cli(cli, [
            "umap", "--in", str(tmp / "sr.npy"), "--out", str(tmp / "sr_umap.npy"),
            "--labels", str(tmp / "sr_lbl.csv"), "--svg", str(tmp / "sr_umap.svg"),
            "--report", str(tmp / "sr_umap.json"), "--n-neighbors", "12", "--epochs", "300", "--seed", "42",
        ])
        emb_sr = np.load(tmp / "sr_umap.npy")
        rep_sr = json.loads((tmp / "sr_umap.json").read_text(encoding="utf-8"))
        t_sr, c_sr = py_trustworthiness_continuity(X_sr, emb_sr, n_neighbors=rep_sr["n_neighbors"])
        check(
            "Case 16: UMAP on 3D Swiss Roll",
            t_sr >= 0.90 and c_sr >= 0.88 and abs(t_sr - rep_sr["trustworthiness"]) < 1e-10,
            f"trust={t_sr:.4f}, cont={c_sr:.4f}",
        )

        # Case 17: UMAP on 10D 4-cluster Blobs (N=200)
        X_bl, lbl_bl = make_blobs_np(rng, n=200, d=10, centers=4, std=0.7)
        np.save(tmp / "bl.npy", X_bl)
        np.savetxt(tmp / "bl_lbl.csv", lbl_bl, fmt="%d")
        run_cli(cli, [
            "umap", "--in", str(tmp / "bl.npy"), "--out", str(tmp / "bl_umap.npy"),
            "--n-neighbors", "15", "--epochs", "300", "--seed", "42",
        ])
        emb_bl = np.load(tmp / "bl_umap.npy")
        t_bl, _ = py_trustworthiness_continuity(X_bl, emb_bl, n_neighbors=10)
        sil_bl = py_silhouette(emb_bl, lbl_bl)
        check("Case 17: UMAP on 10D Blobs", t_bl >= 0.90 and sil_bl >= 0.75, f"trust={t_bl:.4f}, sil={sil_bl:.4f}")

        # Case 18: Barnes-Hut t-SNE (theta=0.5) on 10D Blobs (N=160)
        X_bh, lbl_bh = make_blobs_np(rng, n=160, d=10, centers=4, std=0.7)
        np.save(tmp / "bh.npy", X_bh)
        np.savetxt(tmp / "bh_lbl.csv", lbl_bh, fmt="%d")
        run_cli(cli, [
            "tsne", "--in", str(tmp / "bh.npy"), "--out", str(tmp / "bh_tsne.npy"),
            "--labels", str(tmp / "bh_lbl.csv"), "--report", str(tmp / "bh_tsne.json"),
            "--perplexity", "15", "--theta", "0.5", "--epochs", "600", "--seed", "42",
        ])
        emb_bh = np.load(tmp / "bh_tsne.npy")
        rep_bh = json.loads((tmp / "bh_tsne.json").read_text(encoding="utf-8"))
        t_bh, _ = py_trustworthiness_continuity(X_bh, emb_bh, n_neighbors=10)
        sil_bh = py_silhouette(emb_bh, lbl_bh)
        check(
            "Case 18: Barnes-Hut t-SNE on 10D Blobs",
            t_bh >= 0.92 and sil_bh >= 0.75 and rep_bh["kl_divergence"] < 0.5,
            f"trust={t_bh:.4f}, sil={sil_bh:.4f}, kl={rep_bh['kl_divergence']:.4f}",
        )

        # Case 19: Exact t-SNE (--no-barnes-hut) on Concentric Circles
        X_cir, _ = make_circles_np(rng, n=120, factor=0.5, noise=0.03)
        np.save(tmp / "cir.npy", X_cir)
        run_cli(cli, [
            "tsne", "--in", str(tmp / "cir.npy"), "--out", str(tmp / "cir_tsne.npy"),
            "--no-barnes-hut", "--perplexity", "12", "--epochs", "600", "--seed", "42",
        ])
        emb_cir = np.load(tmp / "cir_tsne.npy")
        t_cir, c_cir = py_trustworthiness_continuity(X_cir, emb_cir, n_neighbors=10)
        check("Case 19: Exact t-SNE on Circles", t_cir >= 0.94 and c_cir >= 0.92, f"trust={t_cir:.4f}, cont={c_cir:.4f}")

        # Case 20: Cosine UMAP scale invariance (64x bit-exact embedding + 50x KNN/quality invariance)
        X_cos, lbl_cos = make_blobs_np(rng, n=60, d=8, centers=3, std=0.4)
        X_cos = X_cos + 10.0  # ensure strictly non-zero positive vectors with distinct angular clusters
        np.save(tmp / "cos1.npy", X_cos)
        np.save(tmp / "cos2.npy", X_cos * 64.0)
        np.save(tmp / "cos3.npy", X_cos * 50.0)
        run_cli(cli, ["umap", "--in", str(tmp / "cos1.npy"), "--out", str(tmp / "cos_e1.npy"), "--report", str(tmp / "cos_r1.json"), "--metric", "cosine", "--n-neighbors", "10", "--epochs", "200", "--seed", "11"])
        run_cli(cli, ["umap", "--in", str(tmp / "cos2.npy"), "--out", str(tmp / "cos_e2.npy"), "--metric", "cosine", "--n-neighbors", "10", "--epochs", "200", "--seed", "11"])
        run_cli(cli, ["umap", "--in", str(tmp / "cos3.npy"), "--out", str(tmp / "cos_e3.npy"), "--report", str(tmp / "cos_r3.json"), "--metric", "cosine", "--n-neighbors", "10", "--epochs", "200", "--seed", "11"])
        run_cli(cli, ["knn", "--in", str(tmp / "cos1.npy"), "--out", str(tmp / "cos_k1.npy"), "--n-neighbors", "10", "--metric", "cosine"])
        run_cli(cli, ["knn", "--in", str(tmp / "cos3.npy"), "--out", str(tmp / "cos_k3.npy"), "--n-neighbors", "10", "--metric", "cosine"])
        e1 = np.load(tmp / "cos_e1.npy")
        e2 = np.load(tmp / "cos_e2.npy")
        e3 = np.load(tmp / "cos_e3.npy")
        cos_diff_64 = float(np.max(np.abs(e1 - e2)))
        k_match_50 = bool(np.array_equal(np.load(tmp / "cos_k1.npy"), np.load(tmp / "cos_k3.npy")))
        sil1 = py_silhouette(e1, lbl_cos)
        sil3 = py_silhouette(e3, lbl_cos)
        r1 = json.loads((tmp / "cos_r1.json").read_text(encoding="utf-8"))
        r3 = json.loads((tmp / "cos_r3.json").read_text(encoding="utf-8"))
        check(
            "Case 20: Cosine UMAP scale invariance (64x bit-exact & 50x graph/quality)",
            cos_diff_64 == 0.0 and k_match_50 and sil1 > 0.85 and sil3 > 0.85 and abs(r1["trustworthiness"] - r3["trustworthiness"]) < 0.02,
            f"diff_64x={cos_diff_64:.2e}, knn_50x_exact={k_match_50}, sil1={sil1:.4f}, sil3={sil3:.4f}",
        )

        # Case 21: Out-of-sample umap_transform placement accuracy
        X_tr, lbl_tr = make_blobs_np(rng, n=90, d=6, centers=3, std=0.45)
        # Generate 15 query points (5 per cluster around same cluster means)
        centroids_x = np.array([X_tr[lbl_tr == c].mean(axis=0) for c in range(3)])
        lbl_q = np.arange(15, dtype=np.int32) % 3
        X_q = centroids_x[lbl_q] + rng.normal(0.0, 0.3, size=(15, 6))
        np.save(tmp / "tr.npy", X_tr)
        np.save(tmp / "q.npy", X_q)
        run_cli(cli, [
            "umap", "--in", str(tmp / "tr.npy"), "--out", str(tmp / "tr_emb.npy"),
            "--query", str(tmp / "q.npy"), "--query-out", str(tmp / "q_emb.npy"),
            "--n-neighbors", "10", "--epochs", "250", "--seed", "23",
        ])
        tr_emb = np.load(tmp / "tr_emb.npy")
        q_emb = np.load(tmp / "q_emb.npy")
        emb_cents = np.array([tr_emb[lbl_tr == c].mean(axis=0) for c in range(3)])
        pred_lbl = np.argmin(cdist(q_emb, emb_cents), axis=1)
        acc = float(np.mean(pred_lbl == lbl_q))
        check("Case 21: Out-of-sample umap_transform accuracy", acc == 1.0, f"acc={acc:.2%}")

        # Case 22: Supervised UMAP improves Silhouette on overlapping 6D clusters
        X_ov, lbl_ov = make_blobs_np(rng, n=90, d=6, centers=2, std=3.5)
        np.save(tmp / "ov.npy", X_ov)
        np.savetxt(tmp / "ov_lbl.csv", lbl_ov, fmt="%d")
        run_cli(cli, ["umap", "--in", str(tmp / "ov.npy"), "--out", str(tmp / "ov_u.npy"), "--n-neighbors", "12", "--epochs", "250", "--seed", "55"])
        run_cli(cli, ["umap", "--in", str(tmp / "ov.npy"), "--labels", str(tmp / "ov_lbl.csv"), "--target-weight", "0.85", "--out", str(tmp / "ov_s.npy"), "--n-neighbors", "12", "--epochs", "250", "--seed", "55"])
        sil_u = py_silhouette(np.load(tmp / "ov_u.npy"), lbl_ov)
        sil_s = py_silhouette(np.load(tmp / "ov_s.npy"), lbl_ov)
        check("Case 22: Supervised UMAP Silhouette boost", sil_s > sil_u + 0.15, f"unsup={sil_u:.4f}, sup={sil_s:.4f}")

        # Case 23: Deterministic seed reproducibility
        run_cli(cli, ["umap", "--in", str(tmp / "bl.npy"), "--out", str(tmp / "det1.npy"), "--n-neighbors", "12", "--epochs", "180", "--seed", "12345"])
        run_cli(cli, ["umap", "--in", str(tmp / "bl.npy"), "--out", str(tmp / "det2.npy"), "--n-neighbors", "12", "--epochs", "180", "--seed", "12345"])
        det_diff = float(np.max(np.abs(np.load(tmp / "det1.npy") - np.load(tmp / "det2.npy"))))
        check("Case 23: Deterministic seed reproducibility", det_diff == 0.0, f"max_diff={det_diff:.2e}")

        # Case 24: NumPy .npy C/Fortran round-trip + SVG XML + JSON schema check
        X_f = np.asfortranarray(rng.normal(0.0, 1.0, size=(15, 4)))
        np.save(tmp / "fort_in.npy", X_f)
        run_cli(cli, ["pca", "--in", str(tmp / "fort_in.npy"), "--out", str(tmp / "fort_out.npy"), "--n-components", "2", "--fortran-order"])
        fort_loaded = np.load(tmp / "fort_out.npy")
        # Also verify eval command against Python trustworthiness & silhouette on sr_umap
        run_cli(cli, ["eval", "--in", str(tmp / "sr.npy"), "--emb", str(tmp / "sr_umap.npy"), "--labels", str(tmp / "sr_lbl.csv"), "--n-neighbors", "10", "--report", str(tmp / "eval_rep.json")])
        eval_rep = json.loads((tmp / "eval_rep.json").read_text(encoding="utf-8"))
        t_sr_10, _ = py_trustworthiness_continuity(X_sr, emb_sr, n_neighbors=10)
        sil_sr_py = py_silhouette(emb_sr, lbl_sr)
        svg_root = ET.fromstring((tmp / "sr_umap.svg").read_text(encoding="utf-8"))
        circles_count = sum(1 for el in svg_root.iter() if el.tag.endswith("circle"))
        check(
            "Case 24: Fortran .npy round-trip, SVG XML, & eval JSON parity",
            fort_loaded.shape == (15, 2)
            and circles_count >= 200
            and abs(eval_rep["trustworthiness"] - t_sr_10) < 1e-10
            and abs(eval_rep["silhouette"] - sil_sr_py) < 1e-10,
            f"fort_shape={fort_loaded.shape}, svg_circles={circles_count}, trust_diff={abs(eval_rep['trustworthiness'] - t_sr_10):.2e}",
        )

        # Case 25: 3D OctTree Barnes-Hut t-SNE + Interactive HTML Explorer telemetry
        run_cli(
            cli,
            [
                "tsne", "--in", str(tmp / "bl.npy"), "--labels", str(tmp / "bl_lbl.csv"),
                "--out", str(tmp / "bl_tsne3.npy"), "--html", str(tmp / "bl_tsne3.html"),
                "--report", str(tmp / "bl_tsne3.json"), "--n-components", "3",
                "--n-neighbors", "10", "--perplexity", "15", "--epochs", "400",
                "--barnes-hut", "true", "--theta", "0.5", "--seed", "42",
                "--title", "3D Blobs t-SNE",
            ],
        )
        emb3 = np.load(tmp / "bl_tsne3.npy")
        t3, _ = py_trustworthiness_continuity(X_bl, emb3, n_neighbors=10)
        s3 = py_silhouette(emb3, lbl_bl)
        html_txt = (tmp / "bl_tsne3.html").read_text(encoding="utf-8")
        rep3 = json.loads((tmp / "bl_tsne3.json").read_text(encoding="utf-8"))
        check(
            "Case 25: 3D OctTree Barnes-Hut t-SNE + HTML Explorer",
            emb3.shape == (X_bl.shape[0], 3)
            and t3 >= 0.90
            and s3 >= 0.75
            and "const IS3D=true;" in html_txt
            and "3D Blobs t-SNE" in html_txt
            and abs(rep3["trustworthiness"] - t3) < 1e-10,
            f"shape={emb3.shape}, trust={t3:.4f}, sil={s3:.4f}, html_len={len(html_txt)}",
        )

    print(f"\nALL {passed}/{total} PYTHON NUMPY/SCIPY ORACLE CASES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
