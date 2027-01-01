//! FIFO overflow storage for PCM that exceeds the in-memory budget, ported
//! from Dart `lib/services/audio_backlog.dart`.
//!
//! The backlog writes length-prefixed little-endian `f32` frames to a private
//! temporary directory rather than dropping samples and shifting the ASR
//! timeline. Removing the final frame clears and deletes the file, as in the
//! original.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_BACKLOG_ID: AtomicU64 = AtomicU64::new(0);

/// Disk-backed FIFO of float PCM frames. Dropping it clears the temp files.
#[derive(Default)]
pub struct AudioBacklog {
    directory: Option<PathBuf>,
    file: Option<File>,
    read: u64,
    written: u64,
}

impl AudioBacklog {
    pub fn new() -> Self {
        Self::default()
    }

    /// `true` while at least one stored frame has not been removed.
    pub fn is_not_empty(&self) -> bool {
        self.written > self.read
    }

    pub fn is_empty(&self) -> bool {
        !self.is_not_empty()
    }

    /// Current temporary directory, for diagnostics/tests.
    pub fn temporary_directory(&self) -> Option<&std::path::Path> {
        self.directory.as_deref()
    }

    fn create_temp_directory() -> io::Result<PathBuf> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or(0);
        loop {
            let sequence = NEXT_BACKLOG_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "echosub-pcm-{}-{nanos}-{sequence}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(path),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
    }

    pub fn add(&mut self, pcm: &[f32]) -> io::Result<()> {
        let length = u32::try_from(pcm.len()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "audio backlog frame batch exceeds u32::MAX samples",
            )
        })?;
        if self.file.is_none() {
            let directory = Self::create_temp_directory()?;
            let path = directory.join("audio.pcm");
            let file = match OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
            {
                Ok(file) => file,
                Err(error) => {
                    let _ = fs::remove_dir_all(&directory);
                    return Err(error);
                }
            };
            self.directory = Some(directory);
            self.file = Some(file);
        }
        let file = self
            .file
            .as_mut()
            .expect("the backlog file is opened above");
        file.seek(SeekFrom::Start(self.written))?;
        file.write_all(&length.to_le_bytes())?;
        let mut bytes = Vec::with_capacity(pcm.len() * 4);
        for sample in pcm {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        file.write_all(&bytes)?;
        self.written += 4 + bytes.len() as u64;
        Ok(())
    }

    /// Removes and returns the oldest frame. The final removal clears the
    /// temporary file, matching Dart's `clear()` inside `removeFirst()`.
    pub fn remove_first(&mut self) -> io::Result<Vec<f32>> {
        let Some(file) = self.file.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "audio backlog is empty",
            ));
        };
        file.seek(SeekFrom::Start(self.read))?;
        let mut header = [0u8; 4];
        file.read_exact(&mut header)?;
        let length = u32::from_le_bytes(header) as usize;
        let byte_length = length.checked_mul(4).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "audio backlog length overflow")
        })?;
        let mut bytes = vec![0u8; byte_length];
        if let Err(error) = file.read_exact(&mut bytes) {
            return Err(if error.kind() == io::ErrorKind::UnexpectedEof {
                io::Error::new(io::ErrorKind::UnexpectedEof, "Incomplete audio backlog")
            } else {
                error
            });
        }
        let pcm = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        self.read += 4 + byte_length as u64;
        if !self.is_not_empty() {
            self.clear();
        }
        Ok(pcm)
    }

    pub fn clear(&mut self) {
        self.file.take();
        if let Some(directory) = self.directory.take() {
            let _ = fs::remove_dir_all(directory);
        }
        self.read = 0;
        self.written = 0;
    }
}

impl Drop for AudioBacklog {
    fn drop(&mut self) {
        self.clear();
    }
}
