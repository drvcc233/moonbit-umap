# moonbit-umap (`drvcc233/umap`)

Pure-MoonBit **Manifold Learning & Nonlinear Dimensionality Reduction** library and standalone CLI (`cmd/main`), implementing **UMAP** (Uniform Manifold Approximation and Projection, referencing [lmcinnes/umap](https://github.com/lmcinnes/umap)), **2D Quadtree & 3D Octree Barnes-Hut $O(N \log N)$ & Exact t-SNE** (referencing [scikit-learn](https://github.com/scikit-learn/scikit-learn)), **NN-Descent with Random Projection Trees**, **Centered Jacobi PCA**, **Normalized Laplacian Spectral Layout**, **Manifold Evaluation Metrics**, **CSV / NumPy `.npy` 2D I/O**, **Publication-Quality SVG Scatter Plotting**, and **Interactive HTML5 Canvas Explorer (`--html`)**.

All core mathematical algorithms, sparse graph operations, spatial quadtrees/octrees, HTML/SVG generators, and file parsers are written in pure MoonBit with zero C/FFI runtime dependencies in the library package.

---

## Verified Toolchain & Supported Targets

Verified with:

```text
moon 0.1.20261207 (454d7df 2026-12-07)
moonc v1.0.0-rc2+ca74ebe6d (2026-12-04)
moonrun 0.1.20261207 (454d7df 2026-12-07)
```

Supported compilation targets (all verified under `--deny-warn`):
- `wasm`
- `wasm-gc`
- `js`
- `native`

---

## Features & Architecture

- **Core Types & PRNG (`types.mbt`, `prng.mbt`)**:
  - `Matrix` (row-major `Float64` dense matrix with centering, slicing, transpose, finite validation), `SparseGraph` (CSR format with binary-search lookup, transpose, fuzzy union/intersection t-conorm `A + A^T - A*A^T`, and symmetric averaging), `KnnResult`, `ManifoldError`, and deterministic `Xoshiro256ss` PRNG seeded via SplitMix64.
- **11 Pairwise Distance Metrics (`metrics.mbt`)**:
  - `Euclidean`, `SqEuclidean`, `Manhattan`, `Chebyshev`, `Cosine`, `Correlation`, `Minkowski(p)`, `Canberra`, `BrayCurtis`, `Hamming`, and `Jaccard` — all cross-verified against `scipy.spatial.distance.cdist` to machine precision (`<= 1.78e-15`).
- **Nearest-Neighbor Graph (`knn.mbt`)**:
  - Bounded max-heap exact KNN (`knn_exact`, `knn_exact_query`), angular/Euclidean Random Projection Forest (`build_rp_forest`), and iterative **NN-Descent** (`knn_nndescent`) verified at `>= 0.90` (1.0000 on 10D clustered data) recall against exact KNN.
- **Fuzzy Simplicial Sets (`fuzzy.mbt`)**:
  - `smooth_knn_dist` binary search for local bandwidths `sigmas` and connectivity offsets `rhos`, `compute_membership_strengths`, `fuzzy_simplicial_set`, and `categorical_simplicial_set_intersection` for supervised/semi-supervised UMAP.
- **Linear & Spectral Initialization (`init.mbt`)**:
  - Scale-invariant cyclic Jacobi eigensolver (`jacobi_eigen_symmetric`), centered **Jacobi PCA** (`pca_fit`, `pca_transform`, `pca_fit_transform`) handling both `n >= d` (covariance) and `n < d` (dual Gram) shapes, and **Normalized Laplacian Spectral Layout** (`spectral_layout`) via block subspace iteration with Rayleigh-Ritz projection.
- **UMAP (`umap_params.mbt`, `umap.mbt`)**:
  - Levenberg-Marquardt curve fitting `find_ab_params(spread, min_dist)` for `1 / (1 + a * x^(2b))`, `make_epochs_per_sample`, negative-sampling SGD (`umap_fit_transform`), out-of-sample projection (`umap_transform`), and label-blended supervised fitting (`umap_fit_supervised`).
- **t-SNE & Barnes-Hut Quadtree / Octree (`quadtree.mbt`, `octree.mbt`, `tsne.mbt`)**:
  - Perplexity binary search (`tsne_joint_probabilities`), 2D **Barnes-Hut Quadtree** (`QuadTree::build`) and 3D **Barnes-Hut Octree** (`OctTree::build`) `O(N log N)` repulsive force approximations with opening threshold `theta`, early exaggeration, adaptive Jacobs gains, momentum schedule, and exact Student-t fallback (`tsne_fit_transform`).
- **Evaluation Metrics (`eval.mbt`)**:
  - `trustworthiness`, `continuity`, `knn_recall`, `silhouette_score`, `evaluate_embedding`, and `report_to_json`.
- **Benchmark Datasets, I/O & Interactive Explorer (`datasets.mbt`, `io.mbt`, `html.mbt`)**:
  - Deterministic `make_swiss_roll`, `make_s_curve`, `make_blobs`, `make_circles`, and `make_moons`.
  - CSV (`parse_csv`, `parse_labels_csv`, `format_csv`), NumPy `.npy` v1.0/v2.0 2D C-order & Fortran-order (`parse_npy_2d`, `serialize_npy_2d` supporting `<f8`/`>f8`/`<f4`/`>f4`/`<i4`/`>i4`/`<i8`/`>i8`), XML-valid SVG scatter plots (`export_embedding_svg`), and zero-dependency interactive HTML5 2D/3D Canvas explorer (`export_embedding_html` with pan/zoom, 3D orbit drag, tooltips, cluster legend filter, and embedded report badges).

---

## Library Quickstart

```moonbit
// Generate a 3D Swiss Roll manifold and reduce to 2D with UMAP
let ds = @umap.make_swiss_roll(100, noise=0.05, seed=42UL)
let (emb, model) = @umap.umap_reduce(
  ds.data,
  n_components=2,
  n_neighbors=12,
  min_dist=0.1,
  seed=42UL,
)

// Evaluate embedding quality and export SVG + JSON report
let report = @umap.evaluate_embedding(
  ds.data,
  emb,
  algorithm="umap",
  n_neighbors=10,
  labels=Some(ds.labels),
)
let json = @umap.report_to_json(report)
let svg = @umap.export_embedding_svg(emb, labels=Some(ds.labels), title="Swiss Roll UMAP")

// Out-of-sample projection onto the trained UMAP model
let unseen = @umap.make_swiss_roll(10, noise=0.05, seed=99UL)
let projected = @umap.umap_transform(model, unseen.data)

// Barnes-Hut t-SNE and Jacobi PCA
let (tsne_emb, tsne_model) = @umap.tsne_reduce(ds.data, perplexity=15.0, n_iter=500)
let (pca_emb, pca_model) = @umap.pca_fit_transform(ds.data, 2)
```

---

## CLI Usage (`cmd/main`)

```powershell
# Run built-in end-to-end benchmark across Swiss Roll, 10D Blobs, and Circles
moon run cmd/main -- benchmark

# Fit UMAP on .npy or .csv, project unseen queries, and export SVG + JSON report
moon run cmd/main -- umap --in data.npy --out emb.npy --labels labels.csv --svg plot.svg --report rep.json --query test.npy --query-out test_emb.npy --n-neighbors 15 --min-dist 0.1 --metric euclidean --seed 42

# Fit 2D/3D Barnes-Hut t-SNE (use --no-barnes-hut for exact O(N^2) gradient) and export interactive HTML
moon run cmd/main -- tsne --in data.npy --out tsne.npy --n-components 3 --perplexity 20 --theta 0.5 --epochs 800 --html explorer.html --report rep.json

# Fit centered Jacobi PCA
moon run cmd/main -- pca --in data.npy --out pca.npy --n-components 2

# Evaluate any existing embedding
moon run cmd/main -- eval --in data.npy --emb emb.npy --labels labels.csv --report eval.json

# Generate & reduce a built-in dataset
moon run cmd/main -- demo --dataset swiss_roll --n-samples 150 --out demo.csv --svg demo.svg
```

---

## Verification & Oracle Suite

```powershell
moon fmt --check
moon info
moon check --deny-warn --target all
moon test --deny-warn --target all
moon build --target all
moon run cmd/main -- benchmark
python scripts/oracle_verify.py
```

`scripts/oracle_verify.py` verifies 25 end-to-end cross-checks against `numpy` (`2.5.4`) and `scipy` (`1.18.1`), including `scipy.optimize.curve_fit`, all 11 `scipy.spatial.distance.cdist` metrics, `numpy.linalg.svd` PCA parity, NN-Descent recall, Swiss Roll / 10D Blobs / Circles embedding quality, Cosine scale invariance, out-of-sample `umap_transform`, supervised UMAP, deterministic seed reproducibility, Fortran-order `.npy` round-trip, SVG XML validity, and JSON report parity.

---

## Known Scope & Boundaries

- **Barnes-Hut Quadtree**: `O(N log N)` multipole acceleration operates for `n_components == 2`; 1D or 3D+ t-SNE (or `--no-barnes-hut`) automatically uses the exact Student-t gradient.
- **NumPy `.npy` I/O**: `parse_npy_2d` targets 2D numeric arrays (`<f8`/`>f8`/`<f4`/`>f4`/`<i4`/`>i4`/`<i8`/`>i8`, C-order and Fortran-order); 0D/1D/3D+ arrays raise `UnsupportedFormat`.

---

## License & Attribution

Licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
Algorithms reference [lmcinnes/umap](https://github.com/lmcinnes/umap) (BSD-3-Clause) and [scikit-learn](https://github.com/scikit-learn/scikit-learn) (BSD-3-Clause).
