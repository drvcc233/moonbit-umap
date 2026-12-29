///|
fn eval_ab_residuals_and_cost(
  xv : Array[Double],
  yv : Array[Double],
  a : Double,
  b : Double,
) -> Double {
  let mut cost = 0.0
  for i = 0; i < xv.length(); i = i + 1 {
    let x = xv[i]
    let pred = if x <= 0.0 {
      1.0
    } else {
      1.0 / (1.0 + a * @math.pow(x, 2.0 * b))
    }
    let diff = pred - yv[i]
    cost = cost + diff * diff
  }
  cost
}

///|
fn lm_refine_ab(
  xv : Array[Double],
  yv : Array[Double],
  init_a : Double,
  init_b : Double,
) -> (Double, Double, Double) {
  let mut a = init_a
  let mut b = init_b
  let mut cost = eval_ab_residuals_and_cost(xv, yv, a, b)
  let mut lambda = 1.0e-3
  for _iter = 0; _iter < 60; _iter = _iter + 1 {
    let mut j00 = 0.0
    let mut j01 = 0.0
    let mut j11 = 0.0
    let mut g0 = 0.0
    let mut g1 = 0.0
    for i = 0; i < xv.length(); i = i + 1 {
      let x = xv[i]
      if x <= 0.0 {
        continue
      }
      let u = @math.pow(x, 2.0 * b)
      let denom = 1.0 + a * u
      let pred = 1.0 / denom
      let res = pred - yv[i]
      let p2 = pred * pred
      let ja = -p2 * u
      let jb = -p2 * a * u * 2.0 * @math.ln(x)
      j00 = j00 + ja * ja
      j01 = j01 + ja * jb
      j11 = j11 + jb * jb
      g0 = g0 + ja * res
      g1 = g1 + jb * res
    }
    let h00 = j00 + lambda
    let h11 = j11 + lambda
    let det = h00 * h11 - j01 * j01
    if det.abs() < 1.0e-20 {
      break
    }
    // Solve (J^T J + lambda I) * delta = -J^T r
    let da = -(h11 * g0 - j01 * g1) / det
    let db = -(-j01 * g0 + h00 * g1) / det
    let na = a + da
    let nb = b + db
    if na > 1.0e-6 && nb > 1.0e-4 && na < 1.0e6 && nb < 20.0 {
      let ncost = eval_ab_residuals_and_cost(xv, yv, na, nb)
      if ncost < cost {
        let rel = (cost - ncost).abs() / (cost + 1.0e-12)
        a = na
        b = nb
        cost = ncost
        lambda = if lambda * 0.3 > 1.0e-10 { lambda * 0.3 } else { 1.0e-10 }
        if rel < 1.0e-13 && da.abs() + db.abs() < 1.0e-10 {
          break
        }
        continue
      }
    }
    lambda = lambda * 4.0
    if lambda > 1.0e10 {
      break
    }
  }
  (a, b, cost)
}

///|
/// Fits UMAP low-dimensional kernel parameters `(a, b)` for `1 / (1 + a * x^(2b))`
/// to match the piecewise target `1.0` for `x < min_dist`, else `exp(-(x - min_dist) / spread)`.
pub fn find_ab_params(
  spread : Double,
  min_dist : Double,
) -> (Double, Double) raise ManifoldError {
  if !is_finite_f64(spread) || spread <= 0.0 {
    raise ManifoldError::InvalidParameter(
      "spread must be finite and > 0.0, got \{spread}",
    )
  }
  if !is_finite_f64(min_dist) || min_dist < 0.0 {
    raise ManifoldError::InvalidParameter(
      "min_dist must be finite and >= 0.0, got \{min_dist}",
    )
  }
  let n_pts = 300
  let max_x = spread * 3.0
  let step = max_x / (n_pts - 1).to_double()
  let xv = Array::makei(n_pts, fn(i) { i.to_double() * step })
  let yv = Array::makei(n_pts, fn(i) {
    let x = xv[i]
    if x < min_dist {
      1.0
    } else {
      @math.exp(-(x - min_dist) / spread)
    }
  })
  // Coarse grid over (a, b) followed by Levenberg-Marquardt refinement from top starts
  let b_seeds = [0.5, 0.75, 0.9, 1.1, 1.35, 1.7, 2.2]
  let a_seeds = [0.3, 0.8, 1.5, 2.5, 5.0, 12.0]
  let mut best_a = 1.576943460405378
  let mut best_b = 0.8950608781227859
  let mut best_cost = eval_ab_residuals_and_cost(xv, yv, best_a, best_b)
  for b0 in b_seeds {
    for a0 in a_seeds {
      let c = eval_ab_residuals_and_cost(xv, yv, a0, b0)
      if c < best_cost {
        best_cost = c
        best_a = a0
        best_b = b0
      }
    }
  }
  let (ra, rb, rc) = lm_refine_ab(xv, yv, best_a, best_b)
  let (da, db, dc) = lm_refine_ab(xv, yv, 1.0, 1.0)
  if dc < rc {
    (da, db)
  } else {
    (ra, rb)
  }
}

///|
/// Computes UMAP edge sampling schedule (`epochs_per_sample`) matching `lmcinnes/umap`.
pub fn make_epochs_per_sample(
  weights : Array[Double],
  n_epochs : Int32,
) -> Array[Double] {
  let mut max_w = 0.0
  for w in weights {
    if w > max_w {
      max_w = w
    }
  }
  let ne = n_epochs.to_double()
  Array::makei(weights.length(), fn(i) {
    if max_w <= 0.0 || weights[i] <= 0.0 {
      -1.0
    } else {
      let n_samples = ne * (weights[i] / max_w)
      if n_samples > 0.0 {
        ne / n_samples
      } else {
        -1.0
      }
    }
  })
}
