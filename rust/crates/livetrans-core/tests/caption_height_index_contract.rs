//! Contract tests for the Rust port of Dart `CaptionHeightIndex`
//! (`lib/services/caption_stream.dart:11-76`). These are unverified source
//! contracts added during the no-validation porting phase: they have not been
//! compiled or run yet.

use livetrans_core::CaptionHeightIndex;

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() < 1e-9
}

#[test]
fn empty_index_has_zero_total_and_anchor_zero() {
    let index = CaptionHeightIndex::new();
    assert!(index.values.is_empty());
    assert!(close(index.total(), 0.0));
    assert!(close(index.prefix(0), 0.0));
    assert_eq!(index.at(0.0), 0);
    assert_eq!(index.at(100.0), 0);
}

#[test]
fn appends_accumulate_prefix_and_anchor() {
    let mut index = CaptionHeightIndex::new();
    for height in [10.0, 20.0, 30.0, 40.0] {
        index.append(height);
    }
    assert_eq!(index.values, vec![10.0, 20.0, 30.0, 40.0]);
    assert!(close(index.prefix(0), 0.0));
    assert!(close(index.prefix(1), 10.0));
    assert!(close(index.prefix(2), 30.0));
    assert!(close(index.prefix(3), 60.0));
    assert!(close(index.prefix(4), 100.0));
    assert!(close(index.total(), 100.0));
    // `at` returns the largest row whose prefix is <= offset.
    assert_eq!(index.at(0.0), 0);
    assert_eq!(index.at(9.99), 0);
    assert_eq!(index.at(10.0), 1);
    assert_eq!(index.at(29.99), 1);
    assert_eq!(index.at(30.0), 2);
    assert_eq!(index.at(60.0), 3);
    assert_eq!(index.at(70.0), 3);
}

#[test]
fn anchor_clamps_to_last_row_without_panicking_at_or_past_the_end() {
    let mut index = CaptionHeightIndex::new();
    assert_eq!(index.at(0.0), 0);
    index.append(12.5);
    assert_eq!(index.at(0.0), 0);
    assert_eq!(index.at(1000.0), 0);
    index.append(7.5);
    assert_eq!(index.at(12.5), 1);
    assert_eq!(index.at(1e12), 1);
}

#[test]
fn growth_past_sixteen_slots_rebuilds_all_prefix_sums() {
    let mut index = CaptionHeightIndex::new();
    let heights: Vec<f64> = (1..=40).map(|i| i as f64 * 0.75).collect();
    for height in &heights {
        index.append(*height);
    }
    assert_eq!(index.values.len(), 40);
    let mut expected = 0.0;
    for (i, height) in heights.iter().enumerate() {
        expected += height;
        assert!(close(index.prefix(i + 1), expected), "prefix {}", i + 1);
    }
    assert!(close(index.total(), 615.0));
    assert_eq!(index.at(0.0), 0);
    // Rows 0..=2 sum to 0.75 + 1.5 + 2.25 = 4.5.
    assert_eq!(index.at(4.5), 3);
    assert_eq!(index.at(-5.0), 0);
    assert_eq!(index.at(1e12), 39);
}

#[test]
fn set_updates_the_value_and_every_later_prefix() {
    let mut index = CaptionHeightIndex::new();
    for height in [10.0, 20.0, 30.0, 40.0] {
        index.append(height);
    }
    index.set(1, 50.0);
    assert_eq!(index.values, vec![10.0, 50.0, 30.0, 40.0]);
    assert!(close(index.prefix(1), 10.0));
    assert!(close(index.prefix(2), 60.0));
    assert!(close(index.prefix(3), 90.0));
    assert!(close(index.total(), 130.0));
    index.set(3, 5.0);
    assert!(close(index.prefix(4), 95.0));
    assert!(close(index.total(), 95.0));
    assert_eq!(index.at(50.0), 1);
    assert_eq!(index.at(95.0), 3);
}

#[test]
fn reset_estimate_replaces_every_height_and_rebuilds_the_tree_in_linear_time() {
    let mut index = CaptionHeightIndex::new();
    for i in 1..=20 {
        index.append(i as f64);
    }
    index.set(4, 99.0);
    index.reset_estimate(80.0);
    assert_eq!(index.values.len(), 20);
    assert!(index.values.iter().all(|height| *height == 80.0));
    for count in 0..=20 {
        assert!(
            close(index.prefix(count), count as f64 * 80.0),
            "prefix {} after reset",
            count
        );
    }
    assert!(close(index.total(), 1600.0));
    assert_eq!(index.at(0.0), 0);
    assert_eq!(index.at(239.0), 2);
    assert_eq!(index.at(240.0), 3);
    // Appending and correcting an estimate after the reset keeps all sums.
    index.append(40.0);
    index.set(0, 10.0);
    // 20 * 80 (after reset) + 40 (append) - 70 (set row 0 to 10) = 1570.
    assert!(close(index.total(), 1570.0));
    assert!(close(index.prefix(1), 10.0));
    assert!(close(index.prefix(21), 1570.0));
}

#[test]
fn reset_estimate_handles_empty_and_short_trees() {
    let mut index = CaptionHeightIndex::new();
    index.reset_estimate(42.0);
    assert!(index.values.is_empty());
    assert!(close(index.total(), 0.0));
    index.append(1.0);
    index.append(2.0);
    index.reset_estimate(3.5);
    assert!(close(index.prefix(1), 3.5));
    assert!(close(index.prefix(2), 7.0));
}

#[test]
fn clear_drops_values_and_restores_initial_slots() {
    let mut index = CaptionHeightIndex::new();
    for i in 0..30 {
        index.append((i + 1) as f64);
    }
    index.clear();
    assert!(index.values.is_empty());
    assert!(close(index.total(), 0.0));
    assert_eq!(index.at(0.0), 0);
    for height in [4.0, 6.0] {
        index.append(height);
    }
    assert!(close(index.total(), 10.0));
    assert!(close(index.prefix(1), 4.0));
    assert_eq!(index.at(4.0), 1);
}

#[test]
fn fractional_heights_match_naive_prefix_and_anchor_scan() {
    let mut index = CaptionHeightIndex::new();
    let mut seed = 0x1234_5678u32;
    for _ in 0..300 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        index.append((seed % 5000) as f64 / 100.0 + 0.01);
    }
    let mut expected = Vec::with_capacity(index.values.len() + 1);
    expected.push(0.0);
    for height in &index.values {
        expected.push(expected.last().unwrap() + height);
    }
    for (count, wanted) in expected.iter().enumerate() {
        assert!(close(index.prefix(count), *wanted));
    }
    let total = *expected.last().unwrap();
    assert!(close(index.total(), total));
    for probe in [
        0.0,
        0.005,
        0.5,
        total * 0.25,
        total * 0.5,
        total - 0.001,
        total,
    ] {
        let mut wanted = 0usize;
        for (i, value) in expected.iter().enumerate().take(index.values.len()).skip(1) {
            if *value <= probe {
                wanted = i;
            }
        }
        assert_eq!(index.at(probe), wanted, "offset {}", probe);
    }
    for i in (0..index.values.len()).step_by(7) {
        let value = index.values[i] + 1.25;
        index.set(i, value);
        let mut sum = 0.0;
        for (j, height) in index.values.iter().enumerate() {
            sum += height;
            if (j + 1) % 13 == 0 || j == i || j == index.values.len() - 1 {
                assert!(close(index.prefix(j + 1), sum));
            }
        }
    }
}
