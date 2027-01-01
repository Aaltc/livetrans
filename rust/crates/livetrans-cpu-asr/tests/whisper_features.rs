// Run the exact vendored frontend without loading model weights or native inference.
#[path = "../../../vendor/ct2rs/src/whisper/window.rs"]
mod window;

use mel_spec::mel::mel;

#[test]
fn centered_frames_and_global_floor_match_faster_whisper() {
    // FeatureExtractor(pcm)[:, :-1], then pad_or_trim(..., 10). The last
    // impulse peaks in the excluded frame but still sets the log floor.
    let mut pcm = vec![0.0; 1291];
    pcm[41] = 0.25;
    pcm[1280] = 1.0;
    for (bins, first, floor, last) in [
        (80, 0.3769142, -1.3922093, 0.08914262),
        (128, 0.30115503, -1.3450136, 0.08918923),
    ] {
        let filters = mel(16000., 400, bins, None, None, false, true);
        let out = window::extract(&pcm, 480000, 10, 400, 160, &filters).unwrap();
        assert_eq!(out.shape(), &[1, bins, 10]);
        assert!((out[[0, 0, 0]] - first).abs() < 1e-5);
        assert!((out[[0, 0, 4]] - floor).abs() < 1e-5);
        assert!((out[[0, bins - 1, 7]] - last).abs() < 1e-5);
        for band in 0..bins {
            assert_eq!(out[[0, band, 8]], 0.);
            assert_eq!(out[[0, band, 9]], 0.);
        }
    }
}

#[test]
fn chunk_boundaries_do_not_carry_audio_or_normalization() {
    let filters = mel(16000., 400, 80, None, None, false, true);
    let mut pcm = vec![0.; 1280];
    pcm[639] = 1.;
    let out = window::extract(&pcm, 640, 4, 400, 160, &filters).unwrap();
    assert_eq!(out.shape(), &[2, 80, 4]);
    assert!(
        out.outer_iter()
            .nth(1)
            .unwrap()
            .iter()
            .all(|x| (*x + 1.5).abs() < 1e-5)
    );
    let tiny = window::extract(&[1.], 640, 2, 400, 160, &filters).unwrap();
    assert!(tiny.iter().all(|&x| x == 0.));
    assert!(window::extract(&pcm, 640, 2, 400, 160, &filters).is_err());
}

#[test]
fn short_windows_limit_new_tokens_without_clipping_the_prompt() {
    // CT2 uses min(max_length/2, max_length - prefilled_steps).
    for prompt_len in [3, 4, 77, 227] {
        let cap = window::max_length(8192, 16000, prompt_len, 448);
        assert_eq!((cap / 2).min(cap - (prompt_len - 1)), 16);
        assert_eq!(window::max_length(479999, 16000, prompt_len, 448), 448);
    }
    assert_eq!(window::max_length(8192, 16000, 3, 24), 24);
}
