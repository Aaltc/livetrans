fn main() {
    if let Err(error) = livetrans_engine::run_worker() {
        eprintln!("livetrans-whisper-worker failed: {error:#}");
        std::process::exit(2);
    }
}
