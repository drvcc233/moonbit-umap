///|
/// Deterministic Xoshiro256** pseudo-random number generator seeded via SplitMix64.
#derive(Eq, @debug.Debug)
pub(all) struct Xoshiro256ss {
  mut s0 : UInt64
  mut s1 : UInt64
  mut s2 : UInt64
  mut s3 : UInt64
  mut has_spare : Bool
  mut spare : Double
}

///|
fn splitmix64_step(state : UInt64) -> (UInt64, UInt64) {
  let next_state = state + 0x9E3779B97F4A7C15UL
  let mut z = next_state
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
  z = z ^ (z >> 31)
  (next_state, z)
}

///|
fn rotl64(x : UInt64, k : Int32) -> UInt64 {
  (x << k) | (x >> (64 - k))
}

///|
pub fn Xoshiro256ss::from_seed(seed : UInt64) -> Xoshiro256ss {
  let (st1, s0) = splitmix64_step(seed)
  let (st2, s1) = splitmix64_step(st1)
  let (st3, s2) = splitmix64_step(st2)
  let (_, s3) = splitmix64_step(st3)
  { s0, s1, s2, s3, has_spare: false, spare: 0.0, }
}

///|
pub fn Xoshiro256ss::next_u64(self : Xoshiro256ss) -> UInt64 {
  let result = rotl64(self.s1 * 5UL, 7) * 9UL
  let t = self.s1 << 17
  self.s2 = self.s2 ^ self.s0
  self.s3 = self.s3 ^ self.s1
  self.s1 = self.s1 ^ self.s2
  self.s0 = self.s0 ^ self.s3
  self.s2 = self.s2 ^ t
  self.s3 = rotl64(self.s3, 45)
  result
}

///|
/// Uniform `Double` in `[0.0, 1.0)`.
pub fn Xoshiro256ss::next_f64(self : Xoshiro256ss) -> Double {
  (self.next_u64() >> 11).to_double() / 9007199254740992.0
}

///|
/// Uniform integer in `[0, bound)`. Returns 0 if `bound <= 1`.
pub fn Xoshiro256ss::next_int(self : Xoshiro256ss, bound : Int32) -> Int32 {
  if bound <= 1 {
    return 0
  }
  let b = bound.to_uint64()
  let limit = 0xFFFFFFFFFFFFFFFFUL / b * b
  while true {
    let r = self.next_u64()
    if r < limit {
      return (r % b).to_int()
    }
  }
  0
}

///|
/// Uniform `Double` in `[low, high)`.
pub fn Xoshiro256ss::next_range(
  self : Xoshiro256ss,
  low : Double,
  high : Double,
) -> Double {
  low + (high - low) * self.next_f64()
}

///|
/// Standard normal `N(0, 1)` sample via Box-Muller transform.
pub fn Xoshiro256ss::next_normal(self : Xoshiro256ss) -> Double {
  if self.has_spare {
    self.has_spare = false
    return self.spare
  }
  let mut u1 = self.next_f64()
  if u1 < 1.0e-15 {
    u1 = 1.0e-15
  }
  let u2 = self.next_f64()
  let mag = (-2.0 * @math.ln(u1)).sqrt()
  let angle = 6.283185307179586 * u2
  self.spare = mag * @math.sin(angle)
  self.has_spare = true
  mag * @math.cos(angle)
}

///|
/// In-place Fisher-Yates shuffle.
pub fn Xoshiro256ss::shuffle_ints(
  self : Xoshiro256ss,
  arr : Array[Int32],
) -> Unit {
  let n = arr.length()
  let mut i = n - 1
  while i > 0 {
    let j = self.next_int(i + 1)
    let tmp = arr[i]
    arr[i] = arr[j]
    arr[j] = tmp
    i -= 1
  }
}

///|
/// Samples `k` distinct integers from `[0, n)` without replacement.
pub fn Xoshiro256ss::sample_distinct(
  self : Xoshiro256ss,
  n : Int32,
  k : Int32,
) -> Array[Int32] {
  if k <= 0 || n <= 0 {
    return []
  }
  let target = if k < n { k } else { n }
  if target * 4 >= n {
    let pool = Array::makei(n, fn(i) { i })
    for i = 0; i < target; i = i + 1 {
      let j = i + self.next_int(n - i)
      let tmp = pool[i]
      pool[i] = pool[j]
      pool[j] = tmp
    }
    return Array::makei(target, fn(i) { pool[i] })
  }
  let chosen : Array[Int32] = []
  while chosen.length() < target {
    let cand = self.next_int(n)
    let mut seen = false
    for idx in chosen {
      if idx == cand {
        seen = true
        break
      }
    }
    if !seen {
      chosen.push(cand)
    }
  }
  chosen
}
