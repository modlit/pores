//! Shared pieces: a seeded random generator, the exact Euclidean distance transform, a
//! wrap-around Gaussian blur, rank thresholding and sphere stamping.
//!
//! Images have a shape [n0, n1, n2] and are stored in C order, index = (i * n1 + j) * n2 + k
//! for numpy's im[i, j, k]. Phases follow PoreSpy: 1 is pore (True), 0 is solid.

pub type Shape = [usize; 3];

pub fn vol(d: Shape) -> usize {
    d[0] * d[1] * d[2]
}

#[inline]
pub fn idx(d: Shape, a: usize, b: usize, c: usize) -> usize {
    (a * d[1] + b) * d[2] + c
}

#[inline]
pub fn coords(d: Shape, i: usize) -> [usize; 3] {
    [i / (d[1] * d[2]), i / d[2] % d[1], i % d[2]]
}

pub fn strides(d: Shape) -> [usize; 3] {
    [d[1] * d[2], d[2], 1]
}

/// Calls f(base, stride, len) for every line of the image along `axis`.
pub fn lines(d: Shape, axis: usize, mut f: impl FnMut(usize, usize, usize)) {
    let st = strides(d);
    let o: Vec<usize> = (0..3).filter(|&a| a != axis).collect();
    for a in 0..d[o[0]] {
        for b in 0..d[o[1]] {
            f(a * st[o[0]] + b * st[o[1]], st[axis], d[axis]);
        }
    }
}

pub struct Rng(u64, u64, u64, u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Rng(next(), next(), next(), next())
    }
    /// xoshiro256**
    pub fn u64(&mut self) -> u64 {
        let r = self.1.wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.1 << 17;
        self.2 ^= self.0;
        self.3 ^= self.1;
        self.1 ^= self.2;
        self.0 ^= self.3;
        self.2 ^= t;
        self.3 = self.3.rotate_left(45);
        r
    }
    /// Uniform on [0, 1).
    pub fn f64(&mut self) -> f64 {
        (self.u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.u64() >> 32) * n as u64 >> 32) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

pub const BIG: f32 = 1e12;

/// Squared distance transform along one line, Felzenszwalb and Huttenlocher (2012).
/// f holds 0 at sites and BIG elsewhere; the result goes to d.
fn dt1(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k: isize = -1;
    for q in 0..n {
        if f[q] >= BIG {
            continue;
        }
        let fq = f[q] + (q * q) as f32;
        loop {
            if k < 0 {
                k = 0;
                v[0] = q;
                z[0] = -BIG;
                break;
            }
            let p = v[k as usize];
            let s = (fq - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
            if s <= z[k as usize] {
                k -= 1;
            } else {
                k += 1;
                v[k as usize] = q;
                z[k as usize] = s;
                break;
            }
        }
    }
    if k < 0 {
        d.iter_mut().for_each(|x| *x = BIG);
        return;
    }
    let k = k as usize;
    let mut j = 0;
    for q in 0..n {
        while j < k && z[j + 1] < q as f32 {
            j += 1;
        }
        let p = v[j];
        let dq = q as f32 - p as f32;
        d[q] = dq * dq + f[p];
    }
}

/// Squared Euclidean distance from every voxel to the nearest voxel where `fg` is false,
/// as scipy's distance_transform_edt(fg) squared (zero on background voxels). With no
/// background at all, every voxel gets BIG.
pub fn edt_sq(fg: &[u8], d: Shape) -> Vec<f32> {
    let mut out: Vec<f32> = fg.iter().map(|&x| if x != 0 { BIG } else { 0.0 }).collect();
    let m = *d.iter().max().unwrap();
    let (mut f, mut o, mut v, mut z) = (vec![0.0f32; m], vec![0.0f32; m], vec![0usize; m], vec![0.0f32; m + 1]);
    for axis in [2usize, 1, 0] {
        lines(d, axis, |base, st, n| {
            for q in 0..n {
                f[q] = out[base + q * st];
            }
            dt1(&f[..n], &mut o[..n], &mut v, &mut z);
            for q in 0..n {
                out[base + q * st] = o[q].min(BIG);
            }
        });
    }
    out
}

/// Gaussian blur with scipy.ndimage.gaussian_filter's kernel (truncate 4) and wrap boundaries.
pub fn gaussian_wrap(im: &mut [f64], d: Shape, sigma: f64) {
    let rad = (4.0 * sigma + 0.5) as isize;
    let mut w: Vec<f64> = (-rad..=rad).map(|x| (-0.5 * (x * x) as f64 / (sigma * sigma)).exp()).collect();
    let sum: f64 = w.iter().sum();
    w.iter_mut().for_each(|x| *x /= sum);
    let mut line = vec![0.0; *d.iter().max().unwrap()];
    for axis in 0..3 {
        lines(d, axis, |base, st, n| {
            for q in 0..n {
                line[q] = im[base + q * st];
            }
            for q in 0..n as isize {
                let mut t = 0.0;
                for (m, wk) in w.iter().enumerate() {
                    t += wk * line[(q + m as isize - rad).rem_euclid(n as isize) as usize];
                }
                im[base + q as usize * st] = t;
            }
        });
    }
}

/// PoreSpy's all_to_uniform followed by `< porosity`: the voxels whose rank r satisfies
/// r / (N - 1) < porosity become pore.
pub fn rank_threshold(v: &[f64], porosity: f64) -> Vec<u8> {
    let m = v.len();
    let k = ((porosity * (m - 1) as f64).ceil() as usize).min(m);
    if k == 0 {
        return vec![0; m];
    }
    if k >= m {
        return vec![1; m];
    }
    let mut s = v.to_vec();
    let (_, kth, _) = s.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap());
    let t = *kth;
    v.iter().map(|&x| (x < t) as u8).collect()
}

/// Integer offsets with |d| < r (PoreSpy's "smooth" balls).
pub fn ball(r: f64) -> Vec<[i32; 3]> {
    let rr = r.ceil() as i32;
    let mut out = Vec::new();
    for a in -rr..=rr {
        for b in -rr..=rr {
            for c in -rr..=rr {
                if ((a * a + b * b + c * c) as f64) < r * r {
                    out.push([a, b, c]);
                }
            }
        }
    }
    out
}

/// Writes `val` into every in-bounds voxel of the ball at centre c.
#[inline]
pub fn stamp(im: &mut [u8], d: Shape, c: [i32; 3], ball: &[[i32; 3]], val: u8) {
    let (n0, n1, n2) = (d[0] as i32, d[1] as i32, d[2] as i32);
    for o in ball {
        let (a, b, e) = (c[0] + o[0], c[1] + o[1], c[2] + o[2]);
        if a >= 0 && b >= 0 && e >= 0 && a < n0 && b < n1 && e < n2 {
            im[((a * n1 + b) * n2 + e) as usize] = val;
        }
    }
}

pub fn porosity(im: &[u8]) -> f64 {
    im.iter().map(|&x| x as u64).sum::<u64>() as f64 / im.len() as f64
}

/// Inverse of the standard normal CDF (Acklam's rational approximation, one Halley step).
pub fn norm_ppf(p: f64) -> f64 {
    let a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
    let b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    let c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    let d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    let pl = 0.02425;
    let x = if p < pl {
        let q = (-2.0 * p.ln()).sqrt();
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    } else if p <= 1.0 - pl {
        let q = p - 0.5;
        let r = q * q;
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    };
    let e = 0.5 * erfc(-x / std::f64::consts::SQRT_2) - p;
    let u = e * (2.0 * std::f64::consts::PI).sqrt() * (x * x / 2.0).exp();
    x - u / (1.0 + x * u / 2.0)
}

fn erfc(x: f64) -> f64 {
    // Numerical Recipes erfcc, relative error below 1.2e-7, enough for the Halley step.
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t * (-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}
