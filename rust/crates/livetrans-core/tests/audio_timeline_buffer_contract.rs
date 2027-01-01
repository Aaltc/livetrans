//! Ports of the Flutter `test/services/audio_timeline_buffer_test.dart` cases.

use livetrans_core::{
    AUDIO_TIMELINE_DEFAULT_CAPACITY_SAMPLES, AudioTimelineBuffer, ms_to_samples, samples_to_ms,
};

fn ramp(start: i64, count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (start + index as i64) as f32)
        .collect()
}

#[test]
fn time_conversion_rounds_to_nearest() {
    assert_eq!(samples_to_ms(0), 0);
    assert_eq!(samples_to_ms(1), 0);
    assert_eq!(samples_to_ms(8), 1);
    assert_eq!(samples_to_ms(16), 1);
    assert_eq!(samples_to_ms(160), 10);
    assert_eq!(samples_to_ms(16000), 1000);
    assert_eq!(samples_to_ms(80000), 5000);
    assert_eq!(samples_to_ms(240000), 15000);
    assert_eq!(ms_to_samples(0.0), 0);
    assert_eq!(ms_to_samples(1.0), 16);
    assert_eq!(ms_to_samples(500.0), 8000);
    assert_eq!(ms_to_samples(1000.0), 16000);
    assert_eq!(ms_to_samples(250.0), 4000);
    assert_eq!(ms_to_samples(0.5), 8);
}

#[test]
fn default_capacity_and_capacity_for_match() {
    let buffer = AudioTimelineBuffer::default();
    assert_eq!(AUDIO_TIMELINE_DEFAULT_CAPACITY_SAMPLES, 320000);
    assert_eq!(buffer.capacity_samples(), 320000);
    assert_eq!(buffer.capacity_ms(), 20000);
    assert_eq!(buffer.base_sample(), 0);
    assert_eq!(buffer.end_sample(), 0);
    assert_eq!(buffer.len(), 0);
    assert!(buffer.is_empty());
    assert_eq!(buffer.dropped_samples(), 0);
    assert_eq!(AudioTimelineBuffer::capacity_for(15.0, 5.0, 20.0), 640000);
    assert_eq!(AudioTimelineBuffer::capacity_for(4.0, 2.0, 20.0), 320000);
    assert_eq!(AudioTimelineBuffer::capacity_for(4.0, 2.0, 5.0), 192000);
}

#[test]
fn first_append_and_contiguous_appends_extend_the_timeline() {
    let mut buffer = AudioTimelineBuffer::new(16);
    assert_eq!(buffer.append(&ramp(100, 4), 100).unwrap(), 0);
    assert_eq!(buffer.base_sample(), 100);
    assert_eq!(buffer.end_sample(), 104);
    assert_eq!(buffer.len(), 4);
    assert!(!buffer.is_empty());
    assert_eq!(buffer.snapshot(), ramp(100, 4));
    let mut buffer = AudioTimelineBuffer::new(16);
    buffer.append(&ramp(0, 4), 0).unwrap();
    buffer.append(&ramp(4, 4), 4).unwrap();
    assert_eq!(buffer.end_sample(), 8);
    assert_eq!(buffer.extract(0, 8), ramp(0, 8));
    assert_eq!(buffer.extract(2, 6), ramp(2, 4));
    assert_eq!(buffer.extract(5, 8), ramp(5, 3));
    assert_eq!(buffer.append(&[], 1000).unwrap(), 0);
}

#[test]
fn non_contiguous_append_is_rejected_without_changing_the_timeline() {
    let mut buffer = AudioTimelineBuffer::new(16);
    buffer.append(&ramp(0, 4), 0).unwrap();
    assert!(buffer.append(&ramp(5, 4), 5).is_err());
    assert!(buffer.append(&ramp(0, 4), 0).is_err());
    assert_eq!(buffer.end_sample(), 4);
    assert!(buffer.append(&[], 1000).is_ok());
}

#[test]
fn extract_clamps_and_copies() {
    let mut buffer = AudioTimelineBuffer::new(16);
    buffer.append(&ramp(10, 6), 10).unwrap();
    assert_eq!(buffer.extract(8, 13), ramp(10, 3));
    assert_eq!(buffer.extract(12, 20), ramp(12, 4));
    assert_eq!(buffer.extract(0, 100), ramp(10, 6));
    assert!(buffer.extract(0, 10).is_empty());
    assert!(buffer.extract(16, 20).is_empty());
    assert!(buffer.extract(13, 13).is_empty());
    assert!(buffer.extract(14, 12).is_empty());
    let mut output = buffer.extract(10, 14);
    output[1] = -1.0;
    assert_eq!(buffer.extract(10, 14), ramp(10, 4));
    let mut snapshot = buffer.snapshot();
    snapshot[0] = -5.0;
    assert_eq!(buffer.snapshot(), ramp(10, 6));
    let mut input = ramp(0, 4);
    let mut copy = AudioTimelineBuffer::new(16);
    copy.append(&input, 0).unwrap();
    input[0] = 99.0;
    assert_eq!(copy.extract(0, 4), ramp(0, 4));
    assert_eq!(copy.len(), 4);
    assert_eq!(copy.length_ms(), 0);
    let mut long = AudioTimelineBuffer::new(32000);
    long.append(&ramp(0, 8000), 0).unwrap();
    assert_eq!(long.length_ms(), 500);
    long.append(&ramp(8000, 8000), 8000).unwrap();
    assert_eq!(long.length_ms(), 1000);
}

#[test]
fn ring_overflow_drops_oldest_and_reports_it() {
    let mut buffer = AudioTimelineBuffer::new(8);
    assert_eq!(buffer.append(&ramp(0, 8), 0).unwrap(), 0);
    assert_eq!(buffer.append(&ramp(8, 4), 8).unwrap(), 4);
    assert_eq!(buffer.base_sample(), 4);
    assert_eq!(buffer.end_sample(), 12);
    assert_eq!(buffer.len(), 8);
    assert_eq!(buffer.dropped_samples(), 4);
    assert_eq!(buffer.snapshot(), ramp(4, 8));
    assert_eq!(buffer.extract(6, 10), ramp(6, 4));
    assert!(buffer.to_string().contains("base=4"));

    let mut buffer = AudioTimelineBuffer::new(8);
    buffer.append(&ramp(0, 6), 0).unwrap();
    buffer.append(&ramp(6, 6), 6).unwrap();
    assert_eq!(buffer.base_sample(), 4);
    assert_eq!(buffer.extract(4, 12), ramp(4, 8));
    assert_eq!(buffer.extract(7, 11), ramp(7, 4));
    assert_eq!(buffer.extract(11, 12), vec![11.0]);

    let mut buffer = AudioTimelineBuffer::new(8);
    buffer.append(&ramp(0, 6), 0).unwrap();
    assert_eq!(buffer.trim_before(3), 3);
    assert_eq!(buffer.append(&ramp(6, 4), 6).unwrap(), 0);
    assert_eq!(buffer.snapshot(), ramp(3, 7));
    assert_eq!(buffer.extract(8, 10), ramp(8, 2));

    let mut buffer = AudioTimelineBuffer::new(8);
    assert_eq!(buffer.append(&ramp(0, 10), 0).unwrap(), 2);
    assert_eq!(buffer.base_sample(), 2);
    assert_eq!(buffer.snapshot(), ramp(2, 8));
    assert_eq!(buffer.dropped_samples(), 2);

    let mut buffer = AudioTimelineBuffer::new(8);
    buffer.append(&ramp(0, 4), 0).unwrap();
    assert_eq!(buffer.append(&ramp(4, 10), 4).unwrap(), 6);
    assert_eq!(buffer.base_sample(), 6);
    assert_eq!(buffer.snapshot(), ramp(6, 8));
    assert_eq!(buffer.dropped_samples(), 6);

    let mut buffer = AudioTimelineBuffer::new(16);
    for start in (0..100).step_by(4) {
        buffer.append(&ramp(start, 4), start).unwrap();
        assert!(buffer.len() <= 16);
    }
    assert_eq!(buffer.base_sample(), 84);
    assert_eq!(buffer.snapshot(), ramp(84, 16));
    assert_eq!(buffer.dropped_samples(), 84);
}

#[test]
fn trim_reset_clear_and_stats_match() {
    let mut buffer = AudioTimelineBuffer::new(16);
    buffer.append(&ramp(5, 6), 5).unwrap();
    assert_eq!(buffer.trim_before(5), 0);
    assert_eq!(buffer.trim_before(0), 0);
    assert_eq!(buffer.trim_before(8), 3);
    assert_eq!(buffer.snapshot(), vec![8.0, 9.0, 10.0]);
    assert_eq!(buffer.extract(5, 9), vec![8.0]);
    assert_eq!(buffer.trim_before(11), 3);
    assert!(buffer.is_empty());
    assert_eq!(buffer.base_sample(), 11);
    assert_eq!(buffer.dropped_samples(), 6);
    assert_eq!(buffer.trim_before(20), 0);

    let mut buffer = AudioTimelineBuffer::new(16);
    buffer.append(&ramp(0, 8), 0).unwrap();
    buffer.reset(100);
    assert!(buffer.is_empty());
    assert_eq!(buffer.base_sample(), 100);
    assert_eq!(buffer.dropped_samples(), 0);
    buffer.append(&ramp(100, 3), 100).unwrap();
    assert_eq!(buffer.snapshot(), ramp(100, 3));
    buffer.reset(10);
    assert!(buffer.extract(0, 100).is_empty());
    buffer.append(&ramp(10, 4), 10).unwrap();
    assert_eq!(buffer.snapshot(), ramp(10, 4));

    let mut buffer = AudioTimelineBuffer::new(16);
    buffer.append(&ramp(10, 5), 10).unwrap();
    buffer.clear();
    assert_eq!(buffer.base_sample(), 15);
    assert_eq!(buffer.end_sample(), 15);
    assert!(buffer.snapshot().is_empty());

    let mut buffer = AudioTimelineBuffer::new(8);
    buffer.append(&ramp(0, 12), 0).unwrap();
    assert_eq!(buffer.dropped_samples(), 4);
    buffer.reset_stats();
    assert_eq!(buffer.dropped_samples(), 0);
    assert_eq!(buffer.len(), 8);
    assert_eq!(buffer.base_sample(), 4);
    assert_eq!(buffer.trim_before(4), 0);
    assert_eq!(buffer.trim_before(100), 8);
    assert!(buffer.is_empty());
    assert_eq!(buffer.base_sample(), 12);
    assert_eq!(buffer.trim_before(200), 0);
}
