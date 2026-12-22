/// The `k` largest elements of `x` as `(index, value)`, largest first.
///
/// Elements are ranked by [`f32::total_cmp`], so `0.0` ranks above `-0.0`, positive NaN above
/// infinity and negative NaN below negative infinity. Elements that compare equal keep the
/// lower index first, so the order is fully determined and `top_k(x, 1)` names the first
/// maximum, unlike [`argmax_last`]. `k` larger than `x.len()` returns every element. Selection
/// is a partial select over an index buffer of `x.len()` entries, then a sort of the kept `k`.
pub fn top_k(x: &[f32], k: usize) -> Vec<(usize, f32)> {
    let k = k.min(x.len());
    if k == 0 {
        return Vec::new();
    }
    let rank = |a: &usize, b: &usize| x[*b].total_cmp(&x[*a]).then(a.cmp(b));
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.select_nth_unstable_by(k - 1, rank);
    idx.truncate(k);
    idx.sort_unstable_by(rank);
    idx.into_iter().map(|i| (i, x[i])).collect()
}

/// Index of the last maximum of `x` under [`f32::total_cmp`], `None` when `x` is empty.
///
/// Among elements that compare equal the highest index wins, which is what
/// [`Iterator::max_by`] gives. Positive NaN ranks above infinity. The array op
/// [`argmax`](crate::cpu::argmax) instead returns the first maximum and lets the first NaN of
/// either sign win.
pub fn argmax_last(x: &[f32]) -> Option<usize> {
    (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_full_sort_with_ties() {
        let x: Vec<f32> = (0..200)
            .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.5)
            .collect();
        let mut want: Vec<usize> = (0..x.len()).collect();
        want.sort_by(|&a, &b| f64::from(x[b]).total_cmp(&f64::from(x[a])));
        for k in [0, 1, 7, 64, 200, 500] {
            let got = top_k(&x, k);
            assert_eq!(got.len(), k.min(x.len()));
            for (&(i, v), &w) in got.iter().zip(&want) {
                assert_eq!((i, v.to_bits()), (w, x[w].to_bits()));
            }
        }
        assert_eq!(top_k(&[1.0, 3.0, 3.0, 2.0], 2), [(1, 3.0), (2, 3.0)]);
    }

    #[test]
    fn argmax_last_takes_highest_index_of_ties() {
        assert_eq!(argmax_last(&[]), None);
        assert_eq!(argmax_last(&[1.0, 3.0, 2.0, 3.0, -1.0]), Some(3));
        assert_eq!(argmax_last(&[0.0, -0.0]), Some(0));
        assert_eq!(argmax_last(&[f32::INFINITY, f32::NAN, 1.0]), Some(1));
    }
}
