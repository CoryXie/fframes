//! What a path traced picture leaves out when it has to be quick.

use fframes_media::quality::{self, Quality};

use super::Renderer;
use crate::PathTracing;

/// A renderer for the quality that is needed now.
pub(crate) struct Plan {
    pub renderer: Renderer,
    /// Without the frames before and after, see [`TracedShot`](crate::TracedShot).
    pub alone: bool,
    /// The most moments of motion blur.
    pub moments: usize,
}

/// The size and the samples of a step of a player, and whether a better one follows.
fn step(step: u32, samples: u32) -> (f32, u32, bool) {
    match step {
        // Fast enough to play.
        0 => (0.25, samples.min(4), true),
        1 => (0.5, samples.min(8), true),
        _ => {
            let more = 16u32.saturating_mul(4u32.saturating_pow(step - 2));
            (1.0, samples.min(more), more < samples)
        }
    }
}

impl Plan {
    /// The plan for a picture on this thread. A player learns whether it can get better.
    pub fn new(renderer: &Renderer) -> Self {
        let full = Self {
            renderer: renderer.clone(),
            alone: false,
            moments: usize::MAX,
        };
        let Some(mut settings) = renderer.path_tracing else {
            return full;
        };
        settings.samples = quality::samples().unwrap_or(settings.samples).max(1);
        let with = |scale: f32, samples: u32, alone: bool, moments: usize| Self {
            renderer: renderer
                .clone()
                .path_traced(PathTracing {
                    samples,
                    ..settings
                })
                .scaled(scale),
            alone,
            moments,
        };
        match quality::get() {
            Quality::Full => with(1.0, settings.samples, false, usize::MAX),
            Quality::Draft => with(0.5, settings.samples.min(16), false, 4),
            Quality::Glance => with(0.5, settings.samples.min(16), true, 4),
            Quality::Nothing => {
                let mut plan = with(0.05, 1, true, 1);
                plan.renderer.path_tracing = plan.renderer.path_tracing.map(|p| PathTracing {
                    denoise: false,
                    ..p
                });
                plan
            }
            Quality::Step(number) => {
                let (scale, samples, more) = step(number, settings.samples);
                if more {
                    quality::report_unfinished();
                }
                if number == 0 && !renderer.uses_gpu() {
                    // Without ray tracing hardware only the default renderer can play.
                    return Self {
                        renderer: Renderer {
                            path_tracing: None,
                            ..renderer.clone()
                        },
                        alone: true,
                        moments: 1,
                    };
                }
                let moments = if number == 0 { 1 } else { usize::MAX };
                with(scale, samples, true, moments)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn steps_end_at_the_samples_of_the_video() {
        let mut found = Vec::new();
        for number in 0.. {
            let (scale, samples, more) = step(number, 200);
            found.push((scale, samples));
            if !more {
                break;
            }
        }
        let expected = [(0.25, 4), (0.5, 8), (1.0, 16), (1.0, 64), (1.0, 200)];
        assert_eq!(found, expected);
        assert_eq!(step(2, 16), (1.0, 16, false));
        assert_eq!(step(0, 1), (0.25, 1, true));
    }

    #[test]
    fn a_player_gets_quick_pictures_that_can_get_better() {
        let renderer = Renderer::new(400, 200).path_traced(PathTracing::samples(64));
        let plan = |step| {
            let (plan, more) = quality::preview(step, Arc::default(), || Plan::new(&renderer));
            let samples = plan.renderer.path_tracing.map(|p| p.samples);
            (plan.renderer.width, samples, more)
        };
        assert_eq!(plan(1), (200, Some(8), true));
        assert_eq!(plan(2), (400, Some(16), true));
        assert_eq!(plan(3), (400, Some(64), false));
        // Pictures of the default renderer are always finished.
        let fast = Renderer::new(400, 200);
        assert!(!quality::preview(0, Arc::default(), || Plan::new(&fast)).1);
    }
}
