//! Three photorealistic shots with path traced light.

use std::sync::Arc;

use fframes::three_d::*;
use fframes::{AudioMap, Duration, FFramesContext, Frame, Svgr, Video, include_media_dir, svgr};

mod chick;
mod pool;
mod room;

include_media_dir!(pub struct FilmMedia, "examples/path-tracing/media");

pub const WIDTH: usize = 1920;
pub const HEIGHT: usize = 1080;
pub const FPS: usize = 24;
const FONT: &[u8] = include_bytes!("../media/Inter_18pt-ExtraBold.ttf");

/// The frames of one shot.
const SHOT: usize = 3 * FPS;
/// The part of a frame that the shutter is open (180°).
const SHUTTER: f32 = 0.5;
/// How many moments motion blur looks at.
const MOMENTS: usize = 8;

/// A shot makes its scene for each moment from what it made once.
trait Shot: Send + Sync {
    fn title(&self) -> [&'static str; 2];
    /// The scene and the camera at `t` seconds after the start of the shot.
    fn pose(&self, t: f32) -> (Scene, Camera);
    fn exposure(&self) -> f32;
}

pub struct Film {
    /// A `TracedShot` for each camera take keeps the pictures free of flicker.
    shots: Vec<(Box<dyn Shot>, TracedShot)>,
}

impl std::fmt::Debug for Film {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Film").finish_non_exhaustive()
    }
}

impl Default for Film {
    fn default() -> Self {
        let shots: [Box<dyn Shot>; 3] = [
            Box::new(room::Room::new()),
            Box::new(pool::Pool::new()),
            Box::new(chick::Chick::new()),
        ];
        let traced = |shot: Box<dyn Shot>| {
            let renderer = Renderer::new(WIDTH as u32, HEIGHT as u32)
                .bloom(Bloom::default())
                .exposure(shot.exposure())
                .path_traced(PathTracing::samples(64));
            (shot, TracedShot::new(renderer, 0..SHOT))
        };
        Self {
            shots: shots.into_iter().map(traced).collect(),
        }
    }
}

impl Video for Film {
    const FPS: usize = FPS;
    const WIDTH: usize = WIDTH;
    const HEIGHT: usize = HEIGHT;

    fn duration(&self) -> Duration<'_> {
        Duration::Seconds((self.shots.len() * SHOT / FPS) as f32)
    }

    fn audio(&self) -> AudioMap<'_> {
        AudioMap::none()
    }

    fn render_frame<'a>(&'a self, frame: Frame, _: &FFramesContext<'a, '_>) -> Svgr<'a> {
        let (shot, traced) = &self.shots[(frame.index / SHOT).min(self.shots.len() - 1)];
        let index = frame.index % SHOT;
        let image = traced.render_motion_blur(index, MOMENTS, |index, offset| {
            shot.pose((index as f32 + offset * SHUTTER) / FPS as f32)
        });
        let [title, text] = shot.title();
        // The title comes in and goes out with the shot.
        let t = index as f32 / FPS as f32;
        let fade = |x: f32| (x / 0.4).clamp(0.0, 1.0);
        let opacity = fade(t - 0.3) * fade(2.9 - t);
        svgr!(
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1920 1080" width="1920" height="1080">
                <defs>
                    <linearGradient id="shade" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0" stop-color="#000" stop-opacity="0" />
                        <stop offset="1" stop-color="#000" stop-opacity="0.5" />
                    </linearGradient>
                </defs>
                <image href={image.href()} x="0" y="0" width="1920" height="1080" />
                <g opacity={opacity} font-family="Inter 18pt" font-weight="800" fill="#fff">
                    <rect y="800" width="1920" height="280" fill="url(#shade)" />
                    <text x="96" y="950" font-size="64">{title}</text>
                    <text x="96" y="1004" font-size="30" fill-opacity="0.8">{text}</text>
                </g>
            </svg>
        )
    }
}

/// A box between two corners.
fn block(scene: &mut Scene, low: Vec3, high: Vec3, material: Material) {
    let size = high - low;
    let node = Node::mesh(Geometry::cuboid(size.x, size.y, size.z), material);
    scene.add(node.with_position((low + high) * 0.5));
}

/// A solid between a profile of `(radius, height)` points and the Y axis.
fn turned(profile: &[(f32, f32)]) -> Geometry {
    let points: Vec<Vec2> = profile.iter().map(|&(x, y)| vec2(x, y)).collect();
    Geometry::lathe(&points, 128)
}

/// Tiles with joints, as a texture that repeats `times` times.
fn tiles(times: f32) -> Arc<Texture> {
    const SIZE: usize = 64;
    let texels: Vec<u8> = (0..SIZE * SIZE)
        .flat_map(|i| {
            let joint = i % SIZE < 2 || i / SIZE < 2;
            if joint {
                [150, 160, 165, 255]
            } else {
                [226, 238, 240, 255]
            }
        })
        .collect();
    Arc::new(Texture::from_rgba8(SIZE as u32, SIZE as u32, &texels, true).repeat(times, times))
}
