//! Ports of PoreSpy 3.3's generators. Each returns an image of the requested shape (some
//! round it, as PoreSpy does) with 1 = pore. Random generators follow PoreSpy's algorithm
//! step by step but draw from our own random stream, so they match PoreSpy in distribution
//! rather than voxel for voxel.

use crate::core::*;
use std::f64::consts::PI;

pub struct Img {
    pub d: Shape,
    pub v: Vec<u8>,
}

/// ps.generators.blobs(shape, porosity, blobiness): sigma = mean(shape) / (40 blobiness).
pub fn blobs(d: Shape, porosity: f64, blobiness: f64, rng: &mut Rng) -> Img {
    let sigma = (d[0] + d[1] + d[2]) as f64 / 3.0 / (40.0 * blobiness);
    let mut im: Vec<f64> = (0..vol(d)).map(|_| rng.f64()).collect();
    gaussian_wrap(&mut im, d, sigma);
    Img { d, v: rank_threshold(&im, porosity) }
}

/// Solid within distance r of a seed, seeds placed where a uniform field falls below N / V.
fn spheres_from_field(u: &[f32], d: Shape, r: f64, nseeds: usize) -> Vec<u8> {
    let t = nseeds as f32 / u.len() as f32;
    let fg: Vec<u8> = u.iter().map(|&x| (x > t) as u8).collect();
    let e = edt_sq(&fg, d);
    let r2 = (r * r) as f32;
    e.iter().map(|&x| (x >= r2) as u8).collect()
}

/// ps.generators.overlapping_spheres(shape, r, porosity, maxiter=10, tol=0.01)
pub fn overlapping_spheres(d: Shape, r: f64, porosity: f64, rng: &mut Rng) -> Img {
    let bulk = vol(d) as f64;
    let svol = ball(r).len() as f64;
    let n0 = ((1.0 - porosity) * bulk / svol).ceil().max(1.0) as usize;
    let u: Vec<f32> = (0..vol(d)).map(|_| rng.f64() as f32).collect();
    let (mut lo, mut hi) = (n0, 4 * n0);
    let mut im = Vec::new();
    for _ in 0..10 {
        let nn = (lo + hi) / 2;
        im = spheres_from_field(&u, d, r, nn);
        let err = crate::core::porosity(&im) - porosity;
        if err > 0.0 {
            lo = nn;
        } else {
            hi = nn;
        }
        if err.abs() <= 0.01 {
            break;
        }
    }
    Img { d, v: im }
}

/// ps.generators.polydisperse_spheres(shape, porosity, dist, nbins, r_min) with dist a
/// scipy.stats norm (kind 0) or uniform (kind 1) frozen at loc, scale.
pub fn polydisperse_radii(dist: u32, loc: f64, scale: f64, nbins: usize, r_min: f64) -> Vec<f64> {
    let ppf = |q: f64| if dist == 0 { loc + scale * norm_ppf(q) } else { loc + scale * q };
    let cs: Vec<f64> = (0..nbins).map(|i| if nbins == 1 { 0.05 } else { 0.05 + 0.9 * i as f64 / (nbins - 1) as f64 }).collect();
    let rows: Vec<[f64; 2]> = cs.iter().map(|&c| [ppf((1.0 - c) / 2.0), ppf((1.0 + c) / 2.0)]).collect();
    let mut rs = Vec::new();
    for w in rows.windows(2) {
        rs.push(((w[0][0] + w[1][0]) / 2.0).max(r_min));
        rs.push(((w[0][1] + w[1][1]) / 2.0).max(r_min));
    }
    rs
}

pub fn polydisperse_spheres(d: Shape, porosity: f64, rs: &[f64], rng: &mut Rng) -> Img {
    let phi_desired = 1.0 - (1.0 - porosity) / rs.len() as f64;
    let mut im = vec![1u8; vol(d)];
    for &r in rs {
        let phi_im = crate::core::porosity(&im);
        let phi_c = (1.0 - (1.0 - phi_desired) / phi_im).clamp(0.01, 0.999);
        let t = overlapping_spheres(d, r, phi_c, rng);
        for (a, b) in im.iter_mut().zip(&t.v) {
            *a &= *b;
        }
    }
    Img { d, v: im }
}

fn ci(c: [usize; 3]) -> [i32; 3] {
    [c[0] as i32, c[1] as i32, c[2] as i32]
}

/// ps.generators.random_spheres(shape, r, clearance, phi, edges, smooth=True): random
/// sequential addition of non-overlapping spheres. PoreSpy returns the spheres as True;
/// here they are solid.
pub fn random_spheres(d: Shape, r: f64, clearance: f64, phi: f64, contained: bool, rng: &mut Rng) -> (Img, usize) {
    let r = r + 1.0;
    let nn = vol(d);
    let mut options = vec![1u8; nn];
    if contained {
        let t = r as usize;
        for i in 0..nn {
            let c = coords(d, i);
            if (0..3).any(|k| c[k] < t || c[k] + t >= d[k]) {
                options[i] = 0;
            }
        }
    }
    let mut maxiter = 100_000usize;
    if phi < 1.0 {
        let vs = 4.0 / 3.0 * PI * r * r * r;
        maxiter = maxiter.min((phi * nn as f64 / vs).round() as usize);
    }
    let sph = ball(r);
    let excl = ball(2.0 * r + clearance);
    let mut free: Vec<u32> = (0..nn as u32).filter(|&i| options[i as usize] != 0).collect();
    let mut im = vec![1u8; nn];
    let mut count = 0;
    while count < maxiter && !free.is_empty() {
        let k = rng.below(free.len());
        let i = free[k] as usize;
        if options[i] == 0 {
            free.swap_remove(k);
            continue;
        }
        let c = ci(coords(d, i));
        stamp(&mut im, d, c, &sph, 0);
        stamp(&mut options, d, c, &excl, 0);
        count += 1;
    }
    (Img { d, v: im }, count)
}

/// ps.generators.pseudo_gravity_packing(shape, r, clearance, axis, maxiter, phi, smooth=True,
/// edges='contained'): candidate centres are visited from the bottom (index 0 along `axis`)
/// upwards, in random order within each layer, and a sphere goes wherever it fits.
pub fn gravity_packing(d: Shape, r: f64, clearance: f64, axis: usize, phi: f64, maxiter: usize, rng: &mut Rng) -> (Img, usize) {
    let r = r + 1.0;
    let nn = vol(d);
    // Contained: a centre is at least r from the padding outside the image.
    let mut mask = vec![0u8; nn];
    for i in 0..nn {
        let c = coords(d, i);
        if (0..3).all(|k| (c[k] + 1) as f64 >= r && (d[k] - c[k]) as f64 >= r) {
            mask[i] = 1;
        }
    }
    let mut maxiter = maxiter;
    if phi < 1.0 {
        let vs = 4.0 / 3.0 * PI * r * r * r;
        maxiter = maxiter.min((phi * nn as f64 / vs).round() as usize);
    }
    let sph = ball(r);
    let excl = ball(2.0 * r + clearance);
    let mut im = vec![1u8; nn];
    let mut count = 0;
    // Candidates grouped by height along `axis`.
    let mut layers: Vec<Vec<usize>> = vec![Vec::new(); d[axis]];
    for i in 0..nn {
        if mask[i] != 0 {
            layers[coords(d, i)[axis]].push(i);
        }
    }
    'outer: for layer in layers.iter_mut() {
        rng.shuffle(layer);
        for &i in layer.iter() {
            if mask[i] == 0 {
                continue;
            }
            let c = ci(coords(d, i));
            stamp(&mut im, d, c, &sph, 0);
            stamp(&mut mask, d, c, &excl, 0);
            count += 1;
            if count >= maxiter {
                break 'outer;
            }
        }
    }
    (Img { d, v: im }, count)
}

/// Half-width of the rasterised Voronoi edges, chosen so the edge volume matches PoreSpy's
/// one-voxel lines (see the voronoi test). Just under 1/sqrt(2), where the volume jumps as
/// whole rows of voxel centres fall inside.
const EDGE_HALF_WIDTH: f64 = 0.7;

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Distance from p to the line of points equidistant from s0, s1 and s2: the Voronoi edge
/// between their cells, through the triangle's circumcentre, normal to its plane.
fn dist_to_edge(p: [f64; 3], s0: [f64; 3], s1: [f64; 3], s2: [f64; 3]) -> f64 {
    let (a, b) = (sub(s1, s0), sub(s2, s0));
    let axb = cross(a, b);
    let l2 = dot(axb, axb);
    if l2 < 1e-12 {
        return f64::INFINITY;
    }
    let u = [dot(a, a) * b[0] - dot(b, b) * a[0], dot(a, a) * b[1] - dot(b, b) * a[1], dot(a, a) * b[2] - dot(b, b) * a[2]];
    let w = cross(u, axb);
    let c = [s0[0] + w[0] / (2.0 * l2), s0[1] + w[1] / (2.0 * l2), s0[2] + w[2] / (2.0 * l2)];
    let q = cross(sub(p, c), axb);
    (dot(q, q) / l2).sqrt()
}

/// PoreSpy's line_segment: endpoints rounded, then max(|X1 - X0|) + 1 points from a linspace,
/// each rounded half to even as np.rint does.
fn line_segment(x0: [f64; 3], x1: [f64; 3], out: &mut Vec<[i64; 3]>) {
    out.clear();
    let a = x0.map(|v| v.round_ties_even());
    let b = x1.map(|v| v.round_ties_even());
    let l = (0..3).map(|i| (b[i] - a[i]).abs()).fold(0.0, f64::max) as usize + 1;
    for s in 0..l {
        let t = if l == 1 { 0.0 } else { s as f64 / (l - 1) as f64 };
        let p = |i: usize| (a[i] + t * (b[i] - a[i])).round_ties_even() as i64;
        out.push([p(0), p(1), p(2)]);
    }
}

/// PoreSpy's _cylinders: fibres of radius r through a domain padded by 20 voxels, placed one
/// at a time until `count` have reached the image or, if `target` is given, until the
/// porosity falls to it. Returns the fibres placed.
#[allow(clippy::too_many_arguments)]
fn add_cylinders(im: &mut [u8], d: Shape, r: f64, count: usize, target: Option<f64>, phi_max: f64, theta_max: f64, length: Option<f64>, rng: &mut Rng) -> usize {
    let s = [d[0] + 40, d[1] + 40, d[2] + 40];
    let h = ((s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) as f64).sqrt() as i64;
    let length = length.unwrap_or(2.0 * h as f64);
    let rr = ((length / 2.0) as i64).min(2 * h) as f64;
    let l = (h as f64).min(rr);
    let disk = ball(r);
    let mut pts = Vec::new();
    let mut pore = im.iter().map(|&v| v as usize).sum::<usize>();
    let goal = target.map(|t| (t * im.len() as f64) as usize);
    let (mut added, mut tries) = (0, 0);
    let (n0, n1, n2) = (d[0] as i32, d[1] as i32, d[2] as i32);
    let li = l as i64;
    while added < count && tries < 100 * count + 1000 {
        if let Some(g) = goal {
            if pore <= g {
                break;
            }
        }
        tries += 1;
        let x = [rng.f64() * (s[0] as f64 + 2.0 * l), rng.f64() * (s[1] as f64 + 2.0 * l), rng.f64() * (s[2] as f64 + 2.0 * l)];
        let phi = (PI / 2.0 - PI * rng.f64()) * phi_max / 90.0;
        let theta = (PI / 2.0 - PI * rng.f64()) * theta_max / 90.0;
        let e = [rr * phi.cos() * theta.cos(), rr * phi.cos() * theta.sin(), rr * phi.sin()];
        line_segment([x[0] + e[0], x[1] + e[1], x[2] + e[2]], [x[0] - e[0], x[1] - e[1], x[2] - e[2]], &mut pts);
        let before = pore;
        for p in &pts {
            if (0..3).all(|k| p[k] >= li && p[k] < s[k] as i64 + li) {
                // Back to the unpadded image: subtract L, then the 20-voxel pad.
                let c = [(p[0] - li - 20) as i32, (p[1] - li - 20) as i32, (p[2] - li - 20) as i32];
                for o in &disk {
                    let (a, b, f) = (c[0] + o[0], c[1] + o[1], c[2] + o[2]);
                    if a >= 0 && b >= 0 && f >= 0 && a < n0 && b < n1 && f < n2 {
                        let i = ((a * n1 + b) * n2 + f) as usize;
                        pore -= im[i] as usize;
                        im[i] = 0;
                    }
                }
            }
        }
        // PoreSpy counts a fibre once it enters the padded box; we count those that reach
        // the image.
        if pore < before {
            added += 1;
        }
    }
    added
}

/// ps.generators.cylinders(shape, r, ncylinders | porosity, phi_max, theta_max, length).
/// With a porosity, PoreSpy adds fibres in three batches sized from a running estimate of
/// the volume per fibre, which lands about 0.02 short of the target on average and can
/// overshoot badly (or divide by zero) when the first batch barely touches the image. Here
/// fibres go in one at a time until the porosity reaches the target.
#[allow(clippy::too_many_arguments)]
pub fn cylinders(d: Shape, r: f64, ncyl: Option<usize>, porosity: f64, phi_max: f64, theta_max: f64, length: Option<f64>, rng: &mut Rng) -> (Img, usize) {
    let mut im = vec![1u8; vol(d)];
    let k = match ncyl {
        Some(k) => add_cylinders(&mut im, d, r, k, None, phi_max, theta_max, length, rng),
        None => add_cylinders(&mut im, d, r, usize::MAX / 200, Some(porosity), phi_max, theta_max, length, rng),
    };
    (Img { d, v: im }, k)
}

/// ps.generators.voronoi_edges(shape, ncells, r, flat_faces=True). PoreSpy computes the
/// Voronoi tessellation of the seeds and their mirror images and draws each edge as a
/// rasterised line; here a voxel is on an edge when it lies within EDGE_HALF_WIDTH of the
/// line equidistant from its three nearest seeds. The edges are then thickened by r as in
/// PoreSpy (pore where edt(~edges) > r).
pub fn voronoi_edges(d: Shape, ncells: usize, r: f64, rng: &mut Rng) -> Img {
    let mut base: Vec<[i64; 3]> = (0..ncells)
        .map(|_| {
            let mut s = [0i64; 3];
            for (k, v) in s.iter_mut().enumerate() {
                *v = (rng.f64() * (d[k] - 1) as f64).round() as i64;
            }
            s
        })
        .collect();
    base.sort();
    base.dedup();
    // Mirror images across all six faces (numpy's 'symmetric' pad): x -> -1 - x, 2n - 1 - x.
    let mut seeds: Vec<[f64; 3]> = Vec::with_capacity(27 * base.len());
    for s in &base {
        for mx in 0..3 {
            for my in 0..3 {
                for mz in 0..3 {
                    let m = |x: i64, k: usize, axis: usize| match k {
                        0 => -1 - x,
                        1 => x,
                        _ => 2 * d[axis] as i64 - 1 - x,
                    } as f64;
                    seeds.push([m(s[0], mx, 0), m(s[1], my, 1), m(s[2], mz, 2)]);
                }
            }
        }
    }
    let bsz = 8usize;
    let nb = [d[0].div_ceil(bsz), d[1].div_ceil(bsz), d[2].div_ceil(bsz)];
    let mut edges = vec![0u8; vol(d)];
    let mut cand: Vec<usize> = Vec::new();
    let mut dm: Vec<(f64, f64)> = vec![(0.0, 0.0); seeds.len()];
    for ba in 0..nb[0] {
        for bb in 0..nb[1] {
            for bc in 0..nb[2] {
                let bl = [ba, bb, bc];
                let lo: [f64; 3] = std::array::from_fn(|k| (bl[k] * bsz) as f64);
                let hi: [f64; 3] = std::array::from_fn(|k| ((bl[k] * bsz + bsz).min(d[k]) - 1) as f64);
                for (i, s) in seeds.iter().enumerate() {
                    let (mut dmin, mut dmax) = (0.0, 0.0);
                    for k in 0..3 {
                        let a = if s[k] < lo[k] { lo[k] - s[k] } else if s[k] > hi[k] { s[k] - hi[k] } else { 0.0 };
                        let b = (s[k] - lo[k]).abs().max((s[k] - hi[k]).abs());
                        dmin += a * a;
                        dmax += b * b;
                    }
                    dm[i] = (dmin, dmax);
                }
                let mut maxes: Vec<f64> = dm.iter().map(|x| x.1).collect();
                let third = if maxes.len() >= 3 {
                    *maxes.select_nth_unstable_by(2, |a, b| a.partial_cmp(b).unwrap()).1
                } else {
                    f64::INFINITY
                };
                cand.clear();
                cand.extend((0..seeds.len()).filter(|&i| dm[i].0 <= third));
                for a in lo[0] as usize..=hi[0] as usize {
                    for b in lo[1] as usize..=hi[1] as usize {
                        for c in lo[2] as usize..=hi[2] as usize {
                            let p = [a as f64, b as f64, c as f64];
                            let mut best = [(f64::INFINITY, 0usize); 3];
                            for &i in &cand {
                                let s = &seeds[i];
                                let dd = (p[0] - s[0]).powi(2) + (p[1] - s[1]).powi(2) + (p[2] - s[2]).powi(2);
                                if dd < best[2].0 {
                                    best[2] = (dd, i);
                                    if best[2].0 < best[1].0 {
                                        best.swap(1, 2);
                                        if best[1].0 < best[0].0 {
                                            best.swap(0, 1);
                                        }
                                    }
                                }
                            }
                            if best[2].0.is_infinite() {
                                continue;
                            }
                            let (s0, s1, s2) = (seeds[best[0].1], seeds[best[1].1], seeds[best[2].1]);
                            if dist_to_edge(p, s0, s1, s2) <= EDGE_HALF_WIDTH {
                                edges[idx(d, a, b, c)] = 1;
                            }
                        }
                    }
                }
            }
        }
    }
    let fg: Vec<u8> = edges.iter().map(|&e| 1 - e).collect();
    let e = edt_sq(&fg, d);
    let r2 = (r * r) as f32;
    Img { d, v: e.iter().map(|&x| (x > r2) as u8).collect() }
}

// ---------------------------------------------------------------- simplex noise

const GRAD3: [[f64; 3]; 12] = [
    [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0], [0.0, -1.0, 1.0], [0.0, 1.0, -1.0], [0.0, -1.0, -1.0],
];

struct Simplex {
    perm: [u8; 512],
}

impl Simplex {
    fn new(rng: &mut Rng) -> Simplex {
        let mut p: Vec<u8> = (0..=255u8).collect();
        rng.shuffle(&mut p);
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        Simplex { perm }
    }

    /// Gustavson's 3D simplex noise, roughly in [-1, 1].
    fn noise(&self, x: f64, y: f64, z: f64) -> f64 {
        const F3: f64 = 1.0 / 3.0;
        const G3: f64 = 1.0 / 6.0;
        let s = (x + y + z) * F3;
        let (i, j, k) = ((x + s).floor(), (y + s).floor(), (z + s).floor());
        let t = (i + j + k) * G3;
        let (x0, y0, z0) = (x - (i - t), y - (j - t), z - (k - t));
        let (i1, j1, k1, i2, j2, k2) = if x0 >= y0 {
            if y0 >= z0 { (1, 0, 0, 1, 1, 0) } else if x0 >= z0 { (1, 0, 0, 1, 0, 1) } else { (0, 0, 1, 1, 0, 1) }
        } else if y0 < z0 {
            (0, 0, 1, 0, 1, 1)
        } else if x0 < z0 {
            (0, 1, 0, 0, 1, 1)
        } else {
            (0, 1, 0, 1, 1, 0)
        };
        let offs = [
            (x0, y0, z0, 0, 0, 0),
            (x0 - i1 as f64 + G3, y0 - j1 as f64 + G3, z0 - k1 as f64 + G3, i1, j1, k1),
            (x0 - i2 as f64 + 2.0 * G3, y0 - j2 as f64 + 2.0 * G3, z0 - k2 as f64 + 2.0 * G3, i2, j2, k2),
            (x0 - 1.0 + 3.0 * G3, y0 - 1.0 + 3.0 * G3, z0 - 1.0 + 3.0 * G3, 1, 1, 1),
        ];
        let (ii, jj, kk) = ((i as i64 & 255) as usize, (j as i64 & 255) as usize, (k as i64 & 255) as usize);
        let mut sum = 0.0;
        for (dx, dy, dz, a, b, c) in offs {
            let tt = 0.6 - dx * dx - dy * dy - dz * dz;
            if tt > 0.0 {
                let g = self.perm[ii + a + self.perm[jj + b + self.perm[kk + c] as usize] as usize] as usize % 12;
                let gr = GRAD3[g];
                let t2 = tt * tt;
                sum += t2 * t2 * (gr[0] * dx + gr[1] * dy + gr[2] * dz);
            }
        }
        32.0 * sum
    }
}

/// ps.generators.fractal_noise(shape, porosity, frequency, octaves, gain, mode='simplex'):
/// fractal Brownian motion of simplex noise (lacunarity 2), then ranked and thresholded.
pub fn fractal_noise(d: Shape, porosity: f64, frequency: f64, octaves: usize, gain: f64, rng: &mut Rng) -> Img {
    let sx = Simplex::new(rng);
    let v: Vec<f64> = (0..vol(d))
        .map(|i| {
            let c = coords(d, i);
            let (mut f, mut amp, mut t) = (frequency, 1.0, 0.0);
            for _ in 0..octaves {
                t += amp * sx.noise(c[0] as f64 * f, c[1] as f64 * f, c[2] as f64 * f);
                f *= 2.0;
                amp *= gain;
            }
            t
        })
        .collect();
    Img { d, v: rank_threshold(&v, porosity) }
}

/// ps.generators.lattice_spheres(shape, r, spacing, offset, smooth=True, lattice)
pub fn lattice_spheres(d: Shape, r: f64, spacing: usize, offset: usize, lattice: u32) -> Img {
    let mut seeds = vec![0u8; vol(d)];
    let h = spacing / 2;
    let mut put = |o: [usize; 3]| {
        for a in (o[0]..d[0]).step_by(spacing) {
            for b in (o[1]..d[1]).step_by(spacing) {
                for c in (o[2]..d[2]).step_by(spacing) {
                    seeds[idx(d, a, b, c)] = 1;
                }
            }
        }
    };
    let o = offset;
    put([o, o, o]);
    match lattice {
        1 => put([o + h, o + h, o + h]),
        2 => {
            put([o + h, o + h, o]);
            put([o + h, o, o + h]);
            put([o, o + h, o + h]);
        }
        _ => {}
    }
    let fg: Vec<u8> = seeds.iter().map(|&s| 1 - s).collect();
    let e = edt_sq(&fg, d);
    let r2 = (r * r) as f32;
    Img { d, v: e.iter().map(|&x| (x >= r2) as u8).collect() }
}

/// PoreSpy's tpms_unit_cell methods, in the order used by the `method` index.
pub const TPMS: [&str; 12] = ["schoen", "primitive", "diamond", "diagonal", "diamond2", "lidinoid", "split-p", "neovius", "FKS", "FRD", "pw-hybrid", "iWP"];

fn tpms_value(m: usize, x: f64, y: f64, z: f64) -> f64 {
    let (c, s) = (f64::cos, f64::sin);
    match m {
        0 => s(x) * c(y) + s(y) * c(z) + s(z) * c(x),
        1 => c(x) + c(y) + c(z),
        2 => c(x) * c(y) * c(z) + s(x) * s(y) * s(z),
        3 => 2.0 * (c(x) * c(y) + c(y) * c(z) + c(z) * c(x)) - (c(2.0 * x) + c(2.0 * y) + c(2.0 * z)),
        4 => s(x) * s(y) * s(z) + s(x) * c(y) * c(z) + c(x) * s(y) * c(z) + c(x) * c(y) * s(z),
        5 => s(2.0 * x) * c(y) * s(z) + s(x) * s(2.0 * y) * c(z) + c(x) * s(y) * s(2.0 * z) - c(2.0 * x) * c(2.0 * y) - c(2.0 * y) * c(2.0 * z) - c(2.0 * z) * c(2.0 * x) + 0.3,
        6 => 1.1 * (s(2.0 * x) * c(y) * s(z) + s(x) * s(2.0 * y) * c(z) + c(x) * s(y) * s(2.0 * z)) - 0.2 * (c(2.0 * x) * c(2.0 * y) + c(2.0 * y) * c(2.0 * z) + c(2.0 * z) * c(2.0 * x)) - 0.4 * (c(2.0 * x) + c(2.0 * y) + c(2.0 * z)),
        // PoreSpy 3.3 writes cos(x) twice here; kept so the output matches.
        7 => 3.0 * (c(x) + c(x) + c(z)) + 4.0 * c(x) * c(y) * c(z),
        8 => c(2.0 * x) * s(y) * c(z) + c(2.0 * y) * s(z) * c(x) + c(2.0 * z) * s(x) * c(y),
        9 => 4.0 * c(x) * c(y) * c(z) - (c(2.0 * x) * c(2.0 * y) + c(2.0 * x) * c(2.0 * z) + c(2.0 * y) * c(2.0 * z)),
        10 => 4.0 * (c(x) * c(y) + c(y) * c(z) + c(z) * c(x)) - 3.0 * c(x) * c(y) * c(z) + 2.4,
        _ => 2.0 * (c(x) * c(y) + c(z) * c(x) + c(y) * c(z)) - (c(2.0 * x) + c(2.0 * y) + c(2.0 * z)),
    }
}

/// ps.generators.tile_tpms(ps.generators.tpms_unit_cell(cell, method, skew, phi), reps).
/// numpy's meshgrid default ('xy') puts x along axis 1, y along axis 0 and z along axis 2.
pub fn tpms(cell: usize, reps: [usize; 3], method: usize, skew: f64, phi: f64) -> Img {
    let step: Vec<f64> = (0..cell).map(|i| if cell == 1 { 0.0 } else { 2.0 * PI * i as f64 / (cell - 1) as f64 }).collect();
    let cd = [cell; 3];
    let mut unit = vec![0u8; vol(cd)];
    for a in 0..cell {
        for b in 0..cell {
            for c in 0..cell {
                let v = tpms_value(method, step[b], step[a], step[c]);
                unit[idx(cd, a, b, c)] = (v > skew - phi && v < skew + phi) as u8;
            }
        }
    }
    let d = [cell * reps[0], cell * reps[1], cell * reps[2]];
    let v = (0..vol(d))
        .map(|i| {
            let c = coords(d, i);
            unit[idx(cd, c[0] % cell, c[1] % cell, c[2] % cell)]
        })
        .collect();
    Img { d, v }
}

/// ps.generators.sierpinski_foam(shape, n, mode='upper')
pub fn sierpinski_foam(d: Shape, levels: usize) -> Img {
    let mut count = vec![0u8; vol(d)];
    for i in 0..levels {
        let w = 3usize.pow(i as u32 + 1);
        let s = w / 3;
        let inside = |x: usize| {
            let r = x % w;
            r >= s && r < w - s
        };
        for (j, c) in count.iter_mut().enumerate() {
            let p = coords(d, j);
            if inside(p[0]) && inside(p[1]) && inside(p[2]) {
                *c += 1;
            }
        }
    }
    Img { d, v: count.iter().map(|&c| (c == 0) as u8).collect() }
}

/// ps.generators.random_cantor_dust(shape, n, p, f): at each block size p, p^2, ...,
/// p^(n-1) each block survives with probability f. Each side is rounded up to a multiple of
/// p^n. (PoreSpy then adds p^n to every side once any needs rounding, and upsamples with
/// scipy's zoom, whose blocks are slightly uneven; ours are exact.)
pub fn cantor_dust(d: Shape, levels: usize, p: usize, f: f64, rng: &mut Rng) -> Img {
    let unit = p.pow(levels as u32);
    let d = d.map(|n| n.div_ceil(unit) * unit);
    let mut im = vec![1u8; vol(d)];
    for i in 1..levels {
        let div = p.pow(i as u32);
        let sh = d.map(|n| n / div);
        let mask: Vec<bool> = (0..vol(sh)).map(|_| rng.f64() < f).collect();
        for (j, v) in im.iter_mut().enumerate() {
            let c = coords(d, j);
            if !mask[idx(sh, c[0] / div, c[1] / div, c[2] / div)] {
                *v = 0;
            }
        }
    }
    Img { d, v: im }
}
