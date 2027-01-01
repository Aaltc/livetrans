//! Bounded measurements of real work, including queueing and initialization,
//! ported from Dart `lib/services/pipeline_metrics.dart`.

use std::collections::{HashMap, VecDeque};

use serde::Serialize;

/// The Dart implementation retains the most recent 512 samples per stage.
pub const PIPELINE_METRICS_WINDOW: usize = 512;

#[derive(Debug, Default, Clone)]
pub struct PipelineMetrics {
    samples: HashMap<String, VecDeque<i64>>,
}

/// The Dart `summary(name)` map. An empty stage has no summary (`{}`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PipelineMetricSummary {
    pub count: usize,
    #[serde(rename = "meanMs")]
    pub mean_ms: f64,
    #[serde(rename = "p95Ms")]
    pub p95_ms: i64,
    #[serde(rename = "maxMs")]
    pub max_ms: i64,
}

impl PipelineMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one measurement in milliseconds, dropping the oldest sample
    /// once a stage has more than 512 entries.
    pub fn record(&mut self, stage: &str, milliseconds: i64) {
        let values = self.samples.entry(stage.to_owned()).or_default();
        values.push_back(milliseconds);
        if values.len() > PIPELINE_METRICS_WINDOW {
            values.pop_front();
        }
    }

    pub fn sample_count(&self, stage: &str) -> usize {
        self.samples.get(stage).map_or(0, VecDeque::len)
    }

    /// Nearest-rank p95 (`ceil(count * 0.95) - 1` after sorting), exactly as
    /// the original; values include queued/slow work, not just decode time.
    pub fn summary(&self, stage: &str) -> Option<PipelineMetricSummary> {
        let values = self.samples.get(stage)?;
        if values.is_empty() {
            return None;
        }
        let mut sorted: Vec<i64> = values.iter().copied().collect();
        sorted.sort_unstable();
        let count = sorted.len();
        let total: i128 = sorted.iter().map(|value| i128::from(*value)).sum();
        let p95_index = ((count as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(count - 1);
        Some(PipelineMetricSummary {
            count,
            mean_ms: total as f64 / count as f64,
            p95_ms: sorted[p95_index],
            max_ms: sorted[count - 1],
        })
    }
}
