///|
const PI : Double = 3.141592653589793

///|
/// Synthetic benchmark dataset with feature matrix, integer labels, and continuous manifold coordinate.
#derive(Eq, @debug.Debug)
pub(all) struct LabeledDataset {
  data : Matrix
  labels : Array[Int32]
  t_param : Array[Double]
}

///|
/// Generates a 3D Swiss Roll manifold (`t = 1.5*pi*(1 + 2*u)`), matching `sklearn.datasets.make_swiss_roll`.
pub fn make_swiss_roll(
  n_samples : Int32,
  noise~ : Double = 0.0,
  seed~ : UInt64 = 42UL,
) -> LabeledDataset raise ManifoldError {
  if n_samples < 1 {
    raise ManifoldError::InvalidParameter("n_samples must be >= 1")
  }
  if !is_finite_f64(noise) || noise < 0.0 {
    raise ManifoldError::InvalidParameter("noise must be >= 0.0")
  }
  let rng = Xoshiro256ss::from_seed(seed)
  let flat = Array::make(n_samples * 3, 0.0)
  let labels = Array::make(n_samples, 0)
  let t_param = Array::make(n_samples, 0.0)
  for i = 0; i < n_samples; i = i + 1 {
    let u = rng.next_f64()
    let t = 1.5 * PI * (1.0 + 2.0 * u)
    let y = 21.0 * rng.next_f64()
    let x = t * @math.cos(t) + noise * rng.next_normal()
    let yn = y + noise * rng.next_normal()
    let z = t * @math.sin(t) + noise * rng.next_normal()
    flat[i * 3] = x
    flat[i * 3 + 1] = yn
    flat[i * 3 + 2] = z
    t_param[i] = t
    let bin = (u * 8.0).floor().to_int()
    labels[i] = if bin > 7 { 7 } else { bin }
  }
  { data: { rows: n_samples, cols: 3, data: flat, }, labels, t_param, }
}

///|
/// Generates a 3D S-Curve manifold (`t = 3*pi*(u - 0.5)`), matching `sklearn.datasets.make_s_curve`.
pub fn make_s_curve(
  n_samples : Int32,
  noise~ : Double = 0.0,
  seed~ : UInt64 = 42UL,
) -> LabeledDataset raise ManifoldError {
  if n_samples < 1 {
    raise ManifoldError::InvalidParameter("n_samples must be >= 1")
  }
  if !is_finite_f64(noise) || noise < 0.0 {
    raise ManifoldError::InvalidParameter("noise must be >= 0.0")
  }
  let rng = Xoshiro256ss::from_seed(seed)
  let flat = Array::make(n_samples * 3, 0.0)
  let labels = Array::make(n_samples, 0)
  let t_param = Array::make(n_samples, 0.0)
  for i = 0; i < n_samples; i = i + 1 {
    let u = rng.next_f64()
    let t = 3.0 * PI * (u - 0.5)
    let y = 2.0 * rng.next_f64()
    let sign_t = if t >= 0.0 { 1.0 } else { -1.0 }
    flat[i * 3] = @math.sin(t) + noise * rng.next_normal()
    flat[i * 3 + 1] = y + noise * rng.next_normal()
    flat[i * 3 + 2] = sign_t * (@math.cos(t) - 1.0) + noise * rng.next_normal()
    t_param[i] = t
    let bin = (u * 8.0).floor().to_int()
    labels[i] = if bin > 7 { 7 } else { bin }
  }
  { data: { rows: n_samples, cols: 3, data: flat, }, labels, t_param, }
}

///|
/// Generates isotropic Gaussian blobs in `n_features` dimensions (`sklearn.datasets.make_blobs`).
pub fn make_blobs(
  n_samples : Int32,
  n_features~ : Int32 = 2,
  centers~ : Int32 = 3,
  cluster_std~ : Double = 1.0,
  center_box~ : Double = 10.0,
  seed~ : UInt64 = 42UL,
) -> LabeledDataset raise ManifoldError {
  if n_samples < 1 || n_features < 1 || centers < 1 {
    raise ManifoldError::InvalidParameter(
      "n_samples, n_features, and centers must be >= 1",
    )
  }
  if !is_finite_f64(cluster_std) || cluster_std < 0.0 {
    raise ManifoldError::InvalidParameter("cluster_std must be >= 0.0")
  }
  let rng = Xoshiro256ss::from_seed(seed)
  let center_coords = Array::make(centers * n_features, 0.0)
  for c = 0; c < centers; c = c + 1 {
    for f = 0; f < n_features; f = f + 1 {
      center_coords[c * n_features + f] = rng.next_range(
        -center_box,
        center_box,
      )
    }
  }
  let flat = Array::make(n_samples * n_features, 0.0)
  let labels = Array::make(n_samples, 0)
  let t_param = Array::make(n_samples, 0.0)
  for i = 0; i < n_samples; i = i + 1 {
    let c = i % centers
    labels[i] = c
    t_param[i] = c.to_double()
    for f = 0; f < n_features; f = f + 1 {
      flat[i * n_features + f] = center_coords[c * n_features + f] +
        cluster_std * rng.next_normal()
    }
  }
  { data: { rows: n_samples, cols: n_features, data: flat, }, labels, t_param, }
}

///|
/// Generates two concentric 2D circles (`sklearn.datasets.make_circles`).
pub fn make_circles(
  n_samples : Int32,
  noise~ : Double = 0.0,
  factor~ : Double = 0.8,
  seed~ : UInt64 = 42UL,
) -> LabeledDataset raise ManifoldError {
  if n_samples < 2 {
    raise ManifoldError::InvalidParameter("n_samples must be >= 2")
  }
  if factor <= 0.0 || factor >= 1.0 {
    raise ManifoldError::InvalidParameter("factor must be in (0.0, 1.0)")
  }
  if !is_finite_f64(noise) || noise < 0.0 {
    raise ManifoldError::InvalidParameter("noise must be >= 0.0")
  }
  let rng = Xoshiro256ss::from_seed(seed)
  let n_out = n_samples / 2
  let n_in = n_samples - n_out
  let flat = Array::make(n_samples * 2, 0.0)
  let labels = Array::make(n_samples, 0)
  let t_param = Array::make(n_samples, 0.0)
  for i = 0; i < n_out; i = i + 1 {
    let angle = 2.0 * PI * i.to_double() / n_out.to_double()
    flat[i * 2] = @math.cos(angle) + noise * rng.next_normal()
    flat[i * 2 + 1] = @math.sin(angle) + noise * rng.next_normal()
    labels[i] = 0
    t_param[i] = angle
  }
  for i = 0; i < n_in; i = i + 1 {
    let idx = n_out + i
    let angle = 2.0 * PI * i.to_double() / n_in.to_double()
    flat[idx * 2] = factor * @math.cos(angle) + noise * rng.next_normal()
    flat[idx * 2 + 1] = factor * @math.sin(angle) + noise * rng.next_normal()
    labels[idx] = 1
    t_param[idx] = angle
  }
  { data: { rows: n_samples, cols: 2, data: flat, }, labels, t_param, }
}

///|
/// Generates two interleaving half-circles (`sklearn.datasets.make_moons`).
pub fn make_moons(
  n_samples : Int32,
  noise~ : Double = 0.0,
  seed~ : UInt64 = 42UL,
) -> LabeledDataset raise ManifoldError {
  if n_samples < 2 {
    raise ManifoldError::InvalidParameter("n_samples must be >= 2")
  }
  if !is_finite_f64(noise) || noise < 0.0 {
    raise ManifoldError::InvalidParameter("noise must be >= 0.0")
  }
  let rng = Xoshiro256ss::from_seed(seed)
  let n_top = n_samples / 2
  let n_bot = n_samples - n_top
  let flat = Array::make(n_samples * 2, 0.0)
  let labels = Array::make(n_samples, 0)
  let t_param = Array::make(n_samples, 0.0)
  for i = 0; i < n_top; i = i + 1 {
    let denom = if n_top > 1 { (n_top - 1).to_double() } else { 1.0 }
    let angle = PI * i.to_double() / denom
    flat[i * 2] = @math.cos(angle) + noise * rng.next_normal()
    flat[i * 2 + 1] = @math.sin(angle) + noise * rng.next_normal()
    labels[i] = 0
    t_param[i] = angle
  }
  for i = 0; i < n_bot; i = i + 1 {
    let idx = n_top + i
    let denom = if n_bot > 1 { (n_bot - 1).to_double() } else { 1.0 }
    let angle = PI * i.to_double() / denom
    flat[idx * 2] = 1.0 - @math.cos(angle) + noise * rng.next_normal()
    flat[idx * 2 + 1] = 1.0 - @math.sin(angle) - 0.5 + noise * rng.next_normal()
    labels[idx] = 1
    t_param[idx] = angle
  }
  { data: { rows: n_samples, cols: 2, data: flat, }, labels, t_param, }
}
