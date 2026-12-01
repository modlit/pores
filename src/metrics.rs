//! Measurements of a pore image (1 = pore).

use crate::core::*;

/// ps.filters.local_thickness(im, method='dt', sizes=None): every pore voxel gets the radius
/// of the largest sphere (integer radius) that contains it and fits in the pore space.
pub fn local_thickness(im: &[u8], d: Shape) -> Vec<u8> {
    let dt = edt_sq(im, d);
    let maxsq = im.iter().zip(&dt).filter(|(&p, _)| p != 0).map(|(_, &x)| x).fold(0.0f32, f32::max);
    let maxr = (maxsq.sqrt().floor() as usize).min(*d.iter().max().unwrap()).min(255);
    let mut lt = vec![0u8; im.len()];
    for r in (1..=maxr).rev() {
        let r2 = (r * r) as f32;
        let fg: Vec<u8> = dt.iter().map(|&x| (x < r2) as u8).collect();
        if fg.iter().all(|&x| x != 0) {
            continue;
        }
        let e = edt_sq(&fg, d);
        for i in 0..lt.len() {
            if lt[i] == 0 && e[i] < r2 {
                lt[i] = r as u8;
            }
        }
    }
    lt
}

/// Two-point correlation along the three axes (non-periodic), averaged: the probability that
/// two voxels a distance l apart along an axis are both pore, for l = 0..=lmax. Lines are
/// sampled every second one when the image is large.
pub fn two_point_axes(im: &[u8], d: Shape, lmax: usize) -> Vec<f64> {
    let skip = if vol(d) > 1_000_000 { 2 } else { 1 };
    let mut hits = vec![0u64; lmax + 1];
    let mut pairs = vec![0u64; lmax + 1];
    let mut line = vec![0u8; *d.iter().max().unwrap()];
    let mut k = 0usize;
    for axis in 0..3 {
        lines(d, axis, |base, st, n| {
            k += 1;
            if k % skip != 0 {
                return;
            }
            for q in 0..n {
                line[q] = im[base + q * st];
            }
            for l in 0..=lmax.min(n - 1) {
                let mut h = 0u64;
                for q in 0..n - l {
                    h += (line[q] & line[q + l]) as u64;
                }
                hits[l] += h;
                pairs[l] += (n - l) as u64;
            }
        });
    }
    hits.iter().zip(&pairs).map(|(&h, &p)| if p > 0 { h as f64 / p as f64 } else { 0.0 }).collect()
}

/// Pore chord lengths along all three axes, leaving out chords that touch the boundary
/// (PoreSpy's apply_chords with trim_edges=True). Returns counts by length 0..=max side.
pub fn chords(im: &[u8], d: Shape) -> Vec<u64> {
    let mut hist = vec![0u64; d.iter().max().unwrap() + 1];
    for axis in 0..3 {
        lines(d, axis, |base, st, n| {
            let mut start: Option<usize> = None;
            for q in 0..=n {
                let p = q < n && im[base + q * st] != 0;
                match (p, start) {
                    (true, None) => start = Some(q),
                    (false, Some(s)) => {
                        if s > 0 && q < n {
                            hist[q - s] += 1;
                        }
                        start = None;
                    }
                    _ => {}
                }
            }
        });
    }
    hist
}

/// Porosity of each layer along `axis`.
pub fn profile(im: &[u8], d: Shape, axis: usize) -> Vec<f64> {
    let mut t = vec![0u64; d[axis]];
    for (i, &v) in im.iter().enumerate() {
        t[coords(d, i)[axis]] += v as u64;
    }
    let per = (vol(d) / d[axis]) as f64;
    t.iter().map(|&x| x as f64 / per).collect()
}

/// Pore voxels reachable (6-connected) from the bottom or top face along `axis`.
fn flood(im: &[u8], d: Shape, axis: usize, from_top: bool) -> Vec<u8> {
    let st = strides(d);
    let mut seen = vec![0u8; im.len()];
    let mut stack = Vec::new();
    let q0 = if from_top { d[axis] - 1 } else { 0 };
    for i in 0..im.len() {
        if coords(d, i)[axis] == q0 && im[i] != 0 {
            seen[i] = 1;
            stack.push(i);
        }
    }
    while let Some(i) = stack.pop() {
        let c = coords(d, i);
        for k in 0..3 {
            if c[k] > 0 {
                let j = i - st[k];
                if im[j] != 0 && seen[j] == 0 {
                    seen[j] = 1;
                    stack.push(j);
                }
            }
            if c[k] + 1 < d[k] {
                let j = i + st[k];
                if im[j] != 0 && seen[j] == 0 {
                    seen[j] = 1;
                    stack.push(j);
                }
            }
        }
    }
    seen
}

/// The fraction of the pore space connected to both faces normal to `axis`.
pub fn percolating_fraction(im: &[u8], d: Shape, axis: usize) -> f64 {
    let a = flood(im, d, axis, false);
    let b = flood(im, d, axis, true);
    let pore = im.iter().map(|&x| x as u64).sum::<u64>().max(1);
    a.iter().zip(&b).map(|(&x, &y)| (x & y) as u64).sum::<u64>() as f64 / pore as f64
}

/// Voxel faces between pore and solid per voxel (an overestimate of the true specific
/// surface of smooth shapes by about 3/2 on average).
pub fn face_area(im: &[u8], d: Shape) -> f64 {
    let st = strides(d);
    let mut f = 0u64;
    for i in 0..im.len() {
        let c = coords(d, i);
        for k in 0..3 {
            if c[k] + 1 < d[k] && im[i] != im[i + st[k]] {
                f += 1;
            }
        }
    }
    f as f64 / im.len() as f64
}
