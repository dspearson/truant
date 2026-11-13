//! Sets of address ranges that are looked up once per block or per instruction.
//!
//! The set can be large (the stretches between the functions of a big program: tens of
//! thousands), and a block builder asks about every block: a lookup has to be a binary
//! search, not a walk through the set.

/// Sorted, disjoint address ranges `[start, end)`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Ranges(Vec<(u64, u64)>);

impl Ranges {
    /// Sort `ranges` and merge those that touch or overlap. Empty ranges are dropped.
    pub(crate) fn new(mut ranges: Vec<(u64, u64)>) -> Self {
        ranges.retain(|&(start, end)| start < end);
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        Ranges(merged)
    }

    /// The number of addresses in the ranges.
    #[cfg_attr(not(feature = "aarch64"), allow(dead_code))]
    pub(crate) fn total(&self) -> u64 {
        self.0.iter().map(|&(start, end)| end - start).sum()
    }

    /// True if `va` lies in one of the ranges.
    pub(crate) fn contains(&self, va: u64) -> bool {
        // The first range that ends after `va`.
        let i = self.0.partition_point(|&(_, end)| end <= va);
        self.0.get(i).is_some_and(|&(start, _)| start <= va)
    }

    /// True if any range intersects `[start, end)`.
    pub(crate) fn overlaps(&self, start: u64, end: u64) -> bool {
        // The first range that ends after `start`.
        let i = self.0.partition_point(|&(_, range_end)| range_end <= start);
        self.0
            .get(i)
            .is_some_and(|&(range_start, _)| range_start < end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_merged_and_looked_up() {
        let r = Ranges::new(vec![(10, 20), (15, 30), (40, 50), (30, 35), (7, 7)]);
        assert_eq!(r, Ranges(vec![(10, 35), (40, 50)]));
        assert_eq!(r.total(), 35);

        for (va, inside) in [(9, false), (10, true), (34, true), (35, false), (39, false)] {
            assert_eq!(r.contains(va), inside, "{va}");
        }
        assert!(r.contains(49) && !r.contains(50) && !r.contains(u64::MAX));

        assert!(r.overlaps(0, 11) && r.overlaps(34, 36) && r.overlaps(36, 41));
        assert!(!r.overlaps(0, 10) && !r.overlaps(35, 40) && !r.overlaps(50, 60));
        assert!(r.overlaps(0, u64::MAX));
        assert!(!Ranges::default().overlaps(0, u64::MAX));
        assert!(!Ranges::default().contains(0));
    }

    /// A lookup agrees with a walk through the ranges, whatever they are.
    #[test]
    fn a_lookup_finds_what_a_walk_through_the_ranges_finds() {
        // A fixed pseudo-random sequence: ranges that overlap, touch, nest and repeat.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        let raw: Vec<(u64, u64)> = (0..200)
            .map(|_| {
                let start = next(1000);
                (start, start + next(12))
            })
            .collect();
        let ranges = Ranges::new(raw.clone());
        for va in 0..1020 {
            let walked = raw.iter().any(|&(s, e)| va >= s && va < e);
            assert_eq!(ranges.contains(va), walked, "contains({va})");
            for len in [1, 3, 40] {
                let walked = raw.iter().any(|&(s, e)| s < e && va < e && s < va + len);
                assert_eq!(
                    ranges.overlaps(va, va + len),
                    walked,
                    "overlaps({va}, +{len})"
                );
            }
        }
    }
}
