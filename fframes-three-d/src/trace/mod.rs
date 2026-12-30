//! The path tracer on the CPU. `docs/path-tracing.md` has the design.
//!
//! Each sample follows light backwards from the camera. At each surface it asks the lights
//! directly, and it also follows one bounce. Multiple importance sampling joins the two, so
//! both small bright lights and sharp reflections are clean.

mod air;
mod bsdf;
mod bvh;
mod caustics;
#[cfg(not(target_arch = "wasm32"))]
mod denoise;
pub(crate) mod film;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub(crate) mod gpu;
mod hair;
mod haze;
mod lamp;
mod sampler;
mod sky;
mod smoke;
mod thin_film;
mod turns;

use std::borrow::Cow;
use std::f32::consts::PI;
use std::ops::Range;
use std::sync::atomic::Ordering;

use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;

use crate::material::{Drawn, turned};
use crate::render::outline::with_outlines;
use crate::render::prepare::{self, Lights, World, WorldTri};
use crate::render::shade::{bend, uv_directions};
use crate::scene::Background;
use crate::{Air, Blending, Camera, Fog, Material, Scene, Shading, Side};
use bsdf::{Bsdf, fresnel};
use bvh::{Bvh, Hit, Ray};
use caustics::{Casters, Medium, Photons};
use hair::Hair;
use haze::Haze;
use lamp::View;
pub(crate) use sampler::hash;
use sampler::{Distribution, Rng, basis, mis, triangle};
use sky::Sky;
pub(crate) use smoke::blackbody;
use smoke::{Dice, Volume};

/// The settings of [`Renderer::path_traced`](crate::Renderer::path_traced).
///
/// Path tracing follows light as it bounces between the objects: shadows are soft, colors
/// spill onto what is near, and everything reflects everything. Any mesh with an emissive
/// material is a lamp. The scene is the same as for the default renderer.
///
/// Too few samples show as grain. Twice the samples need twice the time and leave about 70 %
/// of it.
///
/// Glass bends light, see [`Material::glass`](crate::Material::glass). Lamps and suns with a size
/// make bright spots behind it.
///
/// [`Fog`] and [`Material::shadow_catcher`](crate::Material::shadow_catcher) are effects of the
/// picture and not of the light: only the camera sees them, not mirrors and glass. Particles
/// light what is near them. [`Renderer::render_motion_blur`](crate::Renderer::render_motion_blur)
/// shares the samples between the moments, so 16 moments take about a tenth longer than one.
///
/// [`Air`] shows beams of light, and [`Smoke`](crate::Smoke) is smoke, clouds and fire.
///
/// Not supported yet: the `Reflector` (reflections need none) and `ao_map` (corners darken by themselves).
///
/// With the `wgpu` feature of fframes it uses the ray tracing hardware of the GPU, and the CPU
/// where there is none. Both make the same picture, the CPU about a hundred times slower.
///
/// ```rust,ignore
/// let draft = Renderer::new(1920, 1080);
/// let film = draft.clone().path_traced(PathTracing::default());
/// ```
///
/// For a film use [`TracedShot`](crate::TracedShot), which removes flicker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathTracing {
    /// The number of light paths for each pixel. Default 128.
    pub samples: u32,
    /// Stop early where the picture is clean. A block of 8 x 8 pixels gets no more samples when
    /// its grain is below this number, so `samples` is the most that a pixel gets. 0.02 leaves
    /// very little grain to the denoiser, 0.05 is a draft, and 0 takes all samples everywhere.
    /// Motion blur and shadow catchers always do. Default 0.
    pub noise: f32,
    /// How often light bounces before it is lost. Default 8.
    pub bounces: u32,
    /// The brightest that light can be after a bounce. It removes stray white pixels, and
    /// takes a little light from reflected lamps. 0 has no limit. Default 10.
    pub clamp: f32,
    /// Another number gives other grain. Change it in each frame of a film, so that the grain
    /// does not stick to the screen. Default 0.
    pub seed: u32,
    /// Remove the grain that is left with Open Image Denoise. A small number of samples then
    /// looks clean, 32 to 128 are enough for most scenes. It needs the library, see
    /// [`PathTracing::can_denoise`]. Default `true`.
    pub denoise: bool,
    /// Bright patterns of light behind clear glass and water, from suns, bulbs and spots. Glass
    /// casts them with a roughness up to 0.2. They are blurred by about two pixels. Default
    /// `true`. Without them the light of small lamps gets lost in glass.
    pub caustics: bool,
}

impl Default for PathTracing {
    fn default() -> Self {
        Self {
            samples: 128,
            noise: 0.0,
            bounces: 8,
            clamp: 10.0,
            seed: 0,
            denoise: true,
            caustics: true,
        }
    }
}

impl PathTracing {
    /// The default settings with another number of samples.
    pub fn samples(samples: u32) -> Self {
        Self {
            samples,
            ..Self::default()
        }
    }

    /// As many samples as each part of the picture needs, up to 512: few for the sky and for flat
    /// walls, many for glass and soft shadows. See [`PathTracing::noise`]. 0.04 is good for a
    /// film. In a scene where only a part is grainy this takes up to 40 % less time than the same
    /// number everywhere.
    pub fn until_clean(noise: f32) -> Self {
        Self {
            samples: 512,
            noise,
            ..Self::default()
        }
    }

    /// Whether Open Image Denoise is installed. `scripts/install-oidn.sh` of fframes puts it
    /// into `~/.fframes/oidn`. `FFRAMES_OIDN` can name another directory with the library.
    pub fn can_denoise() -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        return denoise::is_available();
        #[cfg(target_arch = "wasm32")]
        return false;
    }
}

/// The sums or means over the samples of each pixel.
#[derive(Default)]
pub(crate) struct Traced {
    /// Premultiplied linear light and coverage, without the shadows on shadow catchers.
    pub light: Vec<Vec4>,
    /// What to add to the light where a shadow catcher is all in shadow.
    pub shade: Vec<Vec4>,
    /// The light on shadow catchers, and what it is without anything in the way. Empty, like
    /// `shade`, in a scene without them.
    pub caught: Vec<Vec4>,
    /// The color of the surface without light. It guides the denoiser.
    pub albedo: Vec<Vec4>,
    /// The direction of the surface. It guides the denoiser.
    pub normal: Vec<Vec4>,
    /// The surface in the middle of each pixel. Shadow catchers come after the other triangles.
    pub hits: Vec<film::Hit>,
    /// The triangles of the scene in world space, to follow the surfaces to other frames.
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    /// The copies that share triangles. Their triangles are not in world space.
    pub copies: Vec<film::Placed>,
}

/// What the denoiser needs to know about the surface that a path shows.
#[derive(Default, Clone, Copy)]
struct Guide {
    albedo: Vec3,
    normal: Vec3,
}

/// Premultiplied linear HDR pixels of the scene, the mean of its moments while the shutter is
/// open.
pub(crate) fn render(
    moments: &[(&Scene, &Camera)],
    size: (usize, usize),
    settings: &PathTracing,
    gpu: bool,
) -> Vec<Vec4> {
    trace(moments, size, settings, gpu).light
}

/// How many more bounces a path gets at most from meeting smoke. Clouds are bright because light
/// goes on in them for long.
const DRIFT: u32 = 64;

/// Pixels that stop early have at least this number of samples.
const LEAST: u32 = 32;
/// After this number of samples they are looked at again.
const LOOK: u32 = 16;
const _: () = assert!(LOOK == caustics::REFRESH);

/// The grain at which blocks of the picture stop, 0 when they do not.
fn noise_limit(settings: &PathTracing, moments: usize, catches: bool) -> f32 {
    if moments > 1 || catches || settings.samples <= LEAST {
        return 0.0;
    }
    settings.noise.max(0.0)
}

/// Whether the 8 x 8 pixels of a block need more samples, from their sums. `albedo.w` is the
/// number of samples and `normal.w` the sum of the squares of their brightness.
fn is_noisy(pixels: impl Iterator<Item = [Vec4; 5]>, limit: f32) -> bool {
    let (mut error, mut brightness, mut count) = (0.0, 0.0, 0.0);
    for [light, albedo, normal, ..] in pixels {
        let n = albedo.w.max(2.0);
        let mean = light.truncate().element_sum() / (3.0 * n);
        error += (normal.w / n - mean * mean).max(0.0) / (n - 1.0);
        brightness += mean.max(0.0);
        count += 1.0;
    }
    // The eye sees grain less where it is bright.
    error > limit * limit * (brightness + 0.01 * count)
}

/// The number of samples of a picture. Each moment has at least one.
fn sample_count(settings: &PathTracing, moments: usize) -> u32 {
    settings.samples.max(moments.max(1) as u32)
}

/// The samples of the moment `index`.
fn share(settings: &PathTracing, moments: usize, index: usize) -> Range<u32> {
    let samples = u64::from(sample_count(settings, moments));
    let at = |i: usize| (samples * i as u64 / moments.max(1) as u64) as u32;
    at(index)..at(index + 1)
}

/// The moments share the samples, so motion blur takes little extra time.
fn trace(
    moments: &[(&Scene, &Camera)],
    size: (usize, usize),
    settings: &PathTracing,
    gpu: bool,
) -> Traced {
    // Of this thread, to look at from the others.
    let stop = fframes_media::quality::stop_signal();
    let stopped = || stop.as_ref().is_some_and(|s| s.load(Ordering::Relaxed));
    turns::apart(|| {
        let _turn = turns::take(moments, gpu);
        // The GPU needs them while it is locked.
        turns::on_all(bsdf::prepare_tables);
        trace_now(moments, size, settings, gpu, &stopped)
    })
}

fn trace_now(
    moments: &[(&Scene, &Camera)],
    (width, height): (usize, usize),
    settings: &PathTracing,
    gpu: bool,
    stopped: &(dyn Fn() -> bool + Sync),
) -> Traced {
    let lined: Vec<_> = (moments.iter())
        .map(|(scene, camera)| (with_outlines(scene, camera), *camera))
        .collect();
    let moments: Vec<(&Scene, &Camera)> = lined.iter().map(|(s, c)| (&**s, *c)).collect();
    let moments = &*moments;
    let cpu = || {
        let mut sum = Traced::default();
        for (i, (scene, camera)) in moments.iter().enumerate() {
            if stopped() && i > 0 {
                break;
            }
            let range = share(settings, moments.len(), i);
            let weight = range.len() as f32 / sample_count(settings, moments.len()) as f32;
            let traced = on_cpu(scene, camera, width, height, settings, range, moments.len());
            sum.add(traced, weight, i == moments.len() / 2);
        }
        sum
    };
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    let mut traced = gpu
        .then(|| gpu::render(moments, (width, height), settings, stopped))
        .flatten()
        .unwrap_or_else(|| turns::on_all(cpu));
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    let mut traced = {
        let _ = gpu;
        turns::on_all(cpu)
    };
    #[cfg(not(target_arch = "wasm32"))]
    if settings.denoise && !traced.light.is_empty() && !stopped() {
        denoise::denoise(&mut traced, width, height);
    }
    traced.add_shadows();
    // The guides have done their work.
    traced.normal = Vec::new();
    traced
}

impl Traced {
    /// Adds the part `weight` of another moment. The surfaces are those of the `middle` one.
    fn add(&mut self, other: Self, weight: f32, middle: bool) {
        let add = |sum: &mut Vec<Vec4>, more: Vec<Vec4>| {
            sum.resize(sum.len().max(more.len()), Vec4::ZERO);
            sum.par_iter_mut()
                .zip(more)
                .for_each(|(a, b)| *a += b * weight);
        };
        add(&mut self.light, other.light);
        add(&mut self.shade, other.shade);
        add(&mut self.caught, other.caught);
        add(&mut self.albedo, other.albedo);
        add(&mut self.normal, other.normal);
        if middle {
            self.hits = other.hits;
            self.positions = other.positions;
            self.triangles = other.triangles;
            self.copies = other.copies;
        }
    }

    /// The part of the light that arrives at the shadow catcher of a pixel, 1 without one.
    fn lit(&self, pixel: usize) -> f32 {
        let caught = self.caught[pixel];
        if caught.y > 0.0 {
            (caught.x / caught.y).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// Puts the shadows on the shadow catchers into the light.
    fn add_shadows(&mut self) {
        for i in 0..self.caught.len() {
            let shadow = self.shade[i] * (1.0 - self.lit(i));
            self.light[i] += shadow;
        }
        (self.shade, self.caught) = (Vec::new(), Vec::new());
    }
}

fn on_cpu(
    scene: &Scene,
    camera: &Camera,
    width: usize,
    height: usize,
    settings: &PathTracing,
    samples: Range<u32>,
    moments: usize,
) -> Traced {
    let mut tracer = Tracer::without_bvh(scene, camera, settings, false);
    tracer.build_bvh();
    let lens = Lens::new(camera, width, height);
    tracer.find_casters(&lens);
    let limit = noise_limit(settings, moments, tracer.solid < tracer.flat);
    let trace = |i: usize, samples: Range<u32>, photons: Option<&Photons>| {
        let mut sums = [Vec4::ZERO; 5];
        let position = Vec2::new((i % width) as f32, (i / width) as f32);
        for sample in samples.clone() {
            let mut rng = Rng::new(i as u32, sample, settings.seed);
            let ray = lens.ray(position + rng.next2(), &mut rng);
            let (light, guide, shadow) = tracer.radiance(ray, photons, &mut rng);
            if light.is_finite() {
                sums[0] += light;
                sums[2].w += (light.truncate().element_sum() / 3.0).powi(2);
            }
            if let Some(shadow) = shadow {
                sums[3] += shadow.shade;
                sums[4] += shadow.light.extend(0.0).extend(0.0);
            }
            sums[1] += guide.albedo.extend(0.0);
            sums[2] += guide.normal.extend(0.0);
        }
        sums[1].w = samples.len() as f32;
        sums
    };
    let mut pixels = vec![[Vec4::ZERO; 5]; width * height];
    let (columns, rows) = (width.div_ceil(8), height.div_ceil(8));
    let mut noisy = vec![true; columns * rows];
    let step = if tracer.casters.is_some() || limit > 0.0 {
        caustics::REFRESH
    } else {
        settings.samples.max(1)
    };
    for first in samples.clone().step_by(step as usize) {
        let part = first..samples.end.min(first.saturating_add(step));
        if limit > 0.0 && first >= samples.start + LEAST {
            let block = |at: usize| {
                let (x, y) = (at % columns * 8, at / columns * 8);
                let rows = y..(y + 8).min(height);
                let pixels = &pixels;
                is_noisy(
                    rows.flat_map(|y| (x..(x + 8).min(width)).map(move |x| pixels[y * width + x])),
                    limit,
                )
            };
            noisy = (0..noisy.len()).into_par_iter().map(block).collect();
        }
        let photons = tracer.photons(first);
        (pixels.par_iter_mut().enumerate()).for_each(|(i, sums)| {
            // A block goes on as long as one beside it does.
            let (x, y) = (i % width / 8, i / width / 8);
            let near = |a: usize, end: usize| a.saturating_sub(1)..(a + 2).min(end);
            if !near(y, rows).any(|y| near(x, columns).any(|x| noisy[y * columns + x])) {
                return;
            }
            let done = samples.start + sums[1].w as u32;
            let more = trace(i, done..done + part.len() as u32, photons.as_ref());
            for (sum, more) in sums.iter_mut().zip(more) {
                *sum += more;
            }
        });
    }
    for sums in &mut pixels {
        let count = sums[1].w.max(1.0);
        *sums = sums.map(|sum| sum / count);
        (sums[1].w, sums[2].w) = (0.0, 0.0);
    }
    let plane = |k: usize| pixels.iter().map(|p| p[k]).collect();
    let surface = |i: usize| {
        let pixel = Vec2::new((i % width) as f32, (i / width) as f32) + 0.5;
        let ray = lens.center_ray(pixel);
        let hit = tracer.surface(&ray);
        hit.map_or(film::Hit::NONE, |hit| film::Hit {
            triangle: hit.triangle,
            weights: hit.uv,
            distance: hit.t,
        })
    };
    let hits = (0..width * height).into_par_iter().map(surface).collect();
    let catches = tracer.solid < tracer.flat;
    let shadow = |k: usize| if catches { plane(k) } else { Vec::new() };
    let (shade, caught) = (shadow(3), shadow(4));
    let (positions, triangles, copies) = tracer.into_triangles();
    Traced {
        light: plane(0),
        shade,
        caught,
        albedo: plane(1),
        normal: plane(2),
        hits,
        positions,
        triangles,
        copies,
    }
}

/// The camera as a thin lens.
#[derive(Debug)]
struct Lens {
    origin: Vec3,
    forward: Vec3,
    /// The vectors from the middle of the image plane at distance 1 to its right and top edge.
    right: Vec3,
    up: Vec3,
    size: Vec2,
    shift: Vec2,
    orthographic: bool,
    /// The radius of the lens and the distance that is sharp.
    aperture: f32,
    focus: f32,
    near: f32,
    far: f32,
}

impl Lens {
    fn new(camera: &Camera, width: usize, height: usize) -> Self {
        let size = Vec2::new(width as f32, height as f32);
        let half = match camera.ortho_height {
            Some(height) => height * 0.5,
            None => (camera.fov.to_radians() * 0.5).tan(),
        };
        let up = camera.up_vector();
        let focus = camera
            .focus
            .filter(|f| f.blur > 0.0 && camera.ortho_height.is_none());
        Self {
            origin: camera.position,
            forward: camera.forward(),
            // `Camera::right` leaves out the roll.
            right: camera.forward().cross(up) * half * size.x / size.y,
            up: up * half,
            size,
            shift: camera.shift,
            orthographic: camera.ortho_height.is_some(),
            // The blur is given for the far background, in pixels of a frame of 1080 lines.
            aperture: focus.map_or(0.0, |f| f.blur / 540.0 * half * f.distance),
            focus: focus.map_or(1.0, |f| f.distance),
            near: camera.near,
            far: camera.far,
        }
    }

    fn ray(&self, pixel: Vec2, rng: &mut Rng) -> Ray {
        let p = pixel / self.size * 2.0 - 1.0 - Vec2::new(self.shift.x, -self.shift.y);
        let offset = self.right * p.x - self.up * p.y;
        let (origin, direction) = if self.orthographic {
            (self.origin + offset, self.forward)
        } else if self.aperture > 0.0 {
            let (sin, cos) = (rng.next() * std::f32::consts::TAU).sin_cos();
            let radius = rng.next().sqrt() * self.aperture;
            let on_lens = (self.right.normalize() * cos + self.up.normalize() * sin) * radius;
            let sharp = (self.forward + offset) * self.focus;
            (self.origin + on_lens, sharp - on_lens)
        } else {
            (self.origin, self.forward + offset)
        };
        self.clipped(origin, direction)
    }

    /// The ray through the middle of the lens.
    fn center_ray(&self, pixel: Vec2) -> Ray {
        let p = pixel / self.size * 2.0 - 1.0 - Vec2::new(self.shift.x, -self.shift.y);
        let offset = self.right * p.x - self.up * p.y;
        if self.orthographic {
            self.clipped(self.origin + offset, self.forward)
        } else {
            self.clipped(self.origin, self.forward + offset)
        }
    }

    /// The pixel that shows `point`, `None` when it is behind the camera.
    fn project(&self, point: Vec3) -> Option<Vec2> {
        let to = point - self.origin;
        if self.orthographic {
            return Some(self.pixel(to));
        }
        self.project_direction(to)
    }

    /// The pixel that shows what is infinitely far in `direction`.
    fn project_direction(&self, direction: Vec3) -> Option<Vec2> {
        let depth = direction.dot(self.forward);
        (depth > 1e-6).then(|| self.pixel(direction / depth))
    }

    fn pixel(&self, offset: Vec3) -> Vec2 {
        let along = |axis: Vec3| offset.dot(axis) / axis.length_squared();
        let p = Vec2::new(along(self.right), -along(self.up));
        (p + Vec2::new(self.shift.x, -self.shift.y) + 1.0) * 0.5 * self.size
    }

    fn clipped(&self, origin: Vec3, direction: Vec3) -> Ray {
        // The clip planes are flat, so the distance along the ray depends on its angle.
        let stretch = direction.length() / direction.dot(self.forward);
        let direction = direction.normalize();
        Ray {
            origin: origin + direction * (self.near * stretch),
            direction,
            max: (self.far - self.near) * stretch,
        }
    }
}

/// A triangle that shines.
struct Emitter {
    triangle: u32,
    area: f32,
}

struct Tracer<'s> {
    /// The triangles of the shadow catchers come after the first `solid` ones.
    world: World<'s>,
    solid: usize,
    /// The number of triangles in world space. After them come those that copies share.
    flat: usize,
    lights: Lights,
    bvh: Bvh,
    catchers: Bvh,
    haze: Haze,
    fog: Option<Fog>,
    air: Option<Air>,
    volumes: Vec<Volume<'s>>,
    casters: Option<Casters>,
    /// What the camera is in.
    around: Medium,
    /// Where the camera is.
    eye: Vec3,
    emitters: Vec<Emitter>,
    /// The emitters by power.
    emitter_choice: Distribution,
    /// The index in `emitters` of each triangle, `u32::MAX` for the others.
    emitter_of: Vec<u32>,
    sky: Sky<'s>,
    background: &'s Background,
    settings: &'s PathTracing,
}

/// The shadow on a shadow catcher.
struct Shadow {
    /// The light on it, and what it is without anything in the way.
    light: Vec2,
    /// What to add to the picture when no light is left.
    shade: Vec4,
}

/// A point on a triangle.
struct Point {
    position: Vec3,
    /// The normal of the triangle, on the side of its front.
    face: Vec3,
    uv: Vec2,
    color: Vec4,
    draw: usize,
    /// The direction of a hair, and how thick it is. `None` for other surfaces.
    strand: Option<(Vec3, f32)>,
    /// How the textures of a drawing are turned, the cosine and the sine.
    turn: Vec2,
}

impl Point {
    /// A place without a surface.
    fn in_air(position: Vec3) -> Self {
        Self {
            position,
            face: Vec3::ZERO,
            uv: Vec2::ZERO,
            color: Vec4::ONE,
            draw: 0,
            strand: None,
            turn: Vec2::X,
        }
    }

    /// Where light goes on from here. Light that goes through a hair starts behind it.
    fn leave(&self, face: Vec3, direction: Vec3) -> Vec3 {
        match self.strand {
            Some((along, width)) if direction.dot(face) < 0.0 => {
                let cos = along.dot(direction);
                let across = (1.0 - cos * cos).max(0.01).sqrt();
                offset(
                    self.position + direction * (width / across),
                    face,
                    direction,
                )
            }
            _ => offset(self.position, face, direction),
        }
    }
}

impl<'s> Tracer<'s> {
    /// Everything except the structure that the CPU needs to find triangles. With `share`, the
    /// copies of large meshes share their triangles, which only the GPU can trace.
    fn without_bvh(
        scene: &'s Scene,
        camera: &Camera,
        settings: &'s PathTracing,
        share: bool,
    ) -> Self {
        let (mut world, lights) = prepare::build_world(scene, share);
        let World { tris, draws, .. } = &mut world;
        let catches =
            |t: &WorldTri| draws[t.draw as usize].material.shading == Shading::ShadowCatcher;
        let caught: Vec<WorldTri> = tris.extract_if(.., |t| catches(t)).collect();
        let solid = tris.len();
        tris.extend(caught);
        let corners: Vec<[Vec3; 3]> = world.tris[..solid]
            .iter()
            .map(|t| t.v.map(|i| world.streams.pos[i as usize]))
            .collect();
        let mut emitters = Vec::new();
        let mut power = Vec::new();
        let mut emitter_of = vec![u32::MAX; corners.len()];
        for (i, [a, b, c]) in corners.iter().enumerate() {
            let material = world.draws[world.tris[i].draw as usize].material;
            let mut light = material.emissive.0 * material.emissive_intensity;
            if material.shading == Shading::Unlit {
                light += material.color.0;
            }
            // Drawings do not shine on each other, and paths find the others by chance.
            if material.drawn().is_some() {
                light = Vec3::ZERO;
            }
            let area = (*b - *a).cross(*c - *a).length() * 0.5;
            let strength = light.element_sum() * area * material.opacity;
            if strength > 0.0 && strength.is_finite() {
                emitter_of[i] = emitters.len() as u32;
                emitters.push(Emitter {
                    triangle: i as u32,
                    area,
                });
                power.push(strength);
            }
        }
        let around = Medium::around(&world, camera.position);
        let flat = world.tris.len();
        let shared = std::mem::take(&mut world.shared);
        world.tris.extend(shared);
        Self {
            flat,
            bvh: Bvh::new(&[]),
            catchers: Bvh::new(&[]),
            haze: Haze::new(std::mem::take(&mut world.sprites)),
            fog: scene.fog,
            air: scene.air.filter(|air| air.density > 0.0),
            volumes: scene.smoke.iter().filter_map(Volume::new).collect(),
            casters: None,
            around,
            eye: camera.position,
            solid,
            emitter_choice: Distribution::new(power),
            emitters,
            emitter_of,
            sky: Sky::new(scene, &lights),
            background: &scene.background,
            world,
            lights,
            settings,
        }
    }

    /// The corners of the triangles, and the copies that share some of them.
    fn into_triangles(self) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<film::Placed>) {
        let triangles = self.world.tris.iter().map(|t| t.v).collect();
        let copies = self.placed().collect();
        (self.world.streams.pos, triangles, copies)
    }

    /// Where each copy is. The triangles of all copies are counted on from those in world space.
    fn placed(&self) -> impl Iterator<Item = film::Placed> {
        let mut start = self.flat as u64;
        self.world.copies.iter().map(move |copy| {
            let placed = film::Placed {
                matrix: copy.matrix,
                start: start.min(u64::from(film::Hit::LOST.triangle)) as u32,
                first: self.flat as u32 + copy.first,
            };
            start += u64::from(copy.count);
            placed
        })
    }

    fn build_bvh(&mut self) {
        let World { streams, tris, .. } = &self.world;
        let corners: Vec<[Vec3; 3]> = tris
            .iter()
            .map(|t| t.v.map(|i| streams.pos[i as usize]))
            .collect();
        self.bvh = Bvh::new(&corners[..self.solid]);
        self.catchers = Bvh::new(&corners[self.solid..]);
        self.haze.build_bvh();
    }

    /// Looks for glass that throws light on other things.
    fn find_casters(&mut self, lens: &Lens) {
        if self.settings.caustics && !self.lights.direct.is_empty() {
            self.casters = Casters::new(&self.world, self.solid, lens, self.settings.samples);
        }
    }

    /// The shadow catcher that the camera sees on the ray, if any.
    fn catcher(&self, ray: &Ray) -> Option<Hit> {
        let index = |triangle: u32| triangle + self.solid as u32;
        let seen = |triangle: u32| !self.is_culled(index(triangle), ray.direction);
        self.catchers.intersect(ray, seen).map(|hit| Hit {
            triangle: index(hit.triangle),
            ..hit
        })
    }

    /// What the camera sees on the ray.
    fn surface(&self, ray: &Ray) -> Option<Hit> {
        let hit = (self.bvh).intersect(ray, |t| !self.is_culled(t, ray.direction));
        let max = hit.map_or(ray.max, |hit| hit.t);
        self.catcher(&Ray { max, ..*ray }).or(hit)
    }

    /// The light on the shadow catcher at `hit`, and what it is without anything in the way.
    fn catch(&self, hit: &Hit, direction: Vec3, rng: &mut Rng, dice: &Dice) -> Vec2 {
        let point = self.point_at(hit);
        let face = if point.face.dot(direction) > 0.0 {
            -point.face
        } else {
            point.face
        };
        // As white paper.
        let scatter = |wi: Vec3| (Vec3::splat(face.dot(wi).max(0.0) / PI), 0.0);
        let [mut lit, mut open] =
            self.direct(&point, face, true, true, 1.0, false, scatter, rng, dice);
        if !self.sky.is_sampled() {
            let (t, b) = basis(face);
            let d = sampler::cosine_hemisphere(rng.next2());
            let direction = t * d.x + b * d.y + face * d.z;
            let sky = self.sky.radiance(direction)
                * self.clearness(point.position, direction, f32::INFINITY);
            if sky != Vec3::ZERO {
                open += sky;
                lit += sky
                    * self.visibility(
                        &Ray {
                            origin: offset(point.position, face, direction),
                            direction,
                            max: f32::INFINITY,
                        },
                        dice,
                        false,
                    );
            }
        }
        Vec2::new(lit.element_sum(), open.element_sum())
    }

    /// The premultiplied light and the coverage that a camera ray sees, and the shadow on a
    /// shadow catcher in front of it.
    fn radiance(
        &self,
        mut ray: Ray,
        photons: Option<&Photons>,
        rng: &mut Rng,
    ) -> (Vec4, Guide, Option<Shadow>) {
        let dice = rng.dice();
        // How often the path met smoke. In a cloud it does so many times.
        let mut drift = 0;
        let mut light = Vec3::ZERO;
        let mut throughput = Vec3::ONE;
        let mut coverage = 0.0;
        // The part of the picture that nothing has covered yet.
        let mut open = 1.0;
        // The way that the ray came from the camera or the last bounce, and where that was.
        let (mut travelled, mut start) = (0.0, ray.origin);
        let mut shadow: Option<Shadow> = None;
        let mut before = Vec4::ZERO;
        // The density of the direction of the ray, infinite for a camera ray.
        let mut density = f32::INFINITY;
        let mut env_intensity = 1.0;
        let mut bounce = 0;
        let mut passed = 0;
        // The next surface is the first one after a bounce.
        let mut fresh = true;
        // The last rough surface has the light of the lamps behind the glass from photons.
        let mut quiet = false;
        // Whether the path went through glass since.
        let mut through = false;
        // The ray comes from a drawing, and does not see others.
        let mut ghost = false;
        // The glass or water around the ray.
        let mut inside = self.around;
        // The wavelength in nanometers after the path met glass that splits light, 0 before.
        let mut wave = 0.0;
        let mut guide = Guide::default();
        // The color of the mirrors before the surface that the guide shows, `None` after it.
        let mut mirrors = Some(Vec3::ONE);
        loop {
            let limit = |c: Vec3| {
                let clamp = self.settings.clamp;
                let max = c.max_element();
                if bounce > 0 && clamp > 0.0 && max > clamp {
                    c * (clamp / max)
                } else {
                    c
                }
            };
            if fresh {
                rng.bounce(bounce);
                fresh = false;
            }
            let camera_ray = bounce == 0;
            // The camera does not see lamps, and photons bring some of their light.
            let finds_lamps = !(camera_ray || quiet && through);
            let hit = self.bvh.intersect(&ray, |triangle| {
                // The camera does not see the culled side, so a room can be filmed through
                // its wall. For light every wall is solid.
                if camera_ray {
                    !self.is_culled(triangle, ray.direction)
                } else {
                    !self.is_lost(triangle, ghost)
                }
            });
            let end = hit.map_or(ray.max, |hit| hit.t);
            let catcher = if camera_ray && shadow.is_none() {
                self.catcher(&Ray { max: end, ..ray })
            } else {
                None
            };
            let mut end = catcher.map_or(end, |hit| hit.t);
            // What the path meets before the surface: its color, how much of the light goes on
            // ahead, and where.
            let mut met: Option<(Vec3, f32, f32)> = None;
            let mut in_smoke = false;
            for volume in &self.volumes {
                let u = rng.next();
                if let Some(way) = volume.meet(ray.origin, ray.direction, end, u, &dice) {
                    met = Some((volume.smoke.color.0, volume.smoke.forward, way));
                    (end, in_smoke) = (way, true);
                }
            }
            for volume in self.volumes.iter().filter(|v| v.burns()) {
                let glow = volume.glow(ray.origin, ray.direction, end, &dice);
                light += limit(throughput * glow);
            }
            // Light in the air before that.
            if let Some(air) = &self.air
                && let Some(part) = air::inside(air, ray.origin, ray.direction, end)
            {
                let (t, p) = air::sample(
                    air,
                    &self.lights.direct,
                    ray.origin,
                    ray.direction,
                    part,
                    rng.next2(),
                );
                let there = Point::in_air(ray.origin + ray.direction * t);
                let scatter = |wi: Vec3| {
                    let phase = smoke::phase(air.forward, ray.direction.dot(wi));
                    (Vec3::splat(phase), phase)
                };
                let [direct, _] = self.direct(
                    &there,
                    Vec3::ZERO,
                    true,
                    true,
                    1.0,
                    false,
                    scatter,
                    rng,
                    &dice,
                );
                let share = air.density * (-air.density * (t - part.0)).exp() / p;
                light += limit(throughput * air.color.0 * direct * share);
                let way = part.0 + air::free_way(air, rng.next());
                if way < part.1 {
                    met = Some((air.color.0, air.forward, way));
                    (end, in_smoke) = (way, false);
                }
            }
            if !self.haze.items.is_empty() {
                let (glow, clear) = self.haze.along(&ray, end, travelled, density);
                light += limit(throughput * glow);
                throughput *= clear;
                if camera_ray {
                    coverage += open * (1.0 - clear);
                    open *= clear;
                }
            }
            if let Some((medium, forward, way)) = met {
                if finds_lamps {
                    light += limit(throughput * self.lamps(&ray, start, travelled, end, density));
                }
                if let Some(color) = mirrors.take() {
                    guide.albedo = color * medium.clamp(Vec3::ZERO, Vec3::ONE);
                }
                if camera_ray {
                    coverage += open;
                }
                let place = ray.origin + ray.direction * way;
                throughput *= medium;
                if in_smoke {
                    let there = Point::in_air(place);
                    let scatter = |wi: Vec3| {
                        let phase = smoke::phase(forward, ray.direction.dot(wi));
                        (Vec3::splat(phase), phase)
                    };
                    let [direct, _] = self.direct(
                        &there,
                        Vec3::ZERO,
                        true,
                        true,
                        1.0,
                        false,
                        scatter,
                        rng,
                        &dice,
                    );
                    light += limit(throughput * direct);
                    drift = (drift + 1).min(DRIFT);
                }
                if bounce >= self.settings.bounces + drift {
                    break;
                }
                let direction = air::turn(forward, ray.direction, rng.next2());
                density = smoke::phase(forward, ray.direction.dot(direction));
                env_intensity = 1.0;
                bounce += 1;
                (quiet, through, ghost) = (false, false, false);
                if !survives(&mut throughput, bounce, rng) {
                    break;
                }
                ray = Ray {
                    origin: place,
                    direction,
                    max: f32::INFINITY,
                };
                (travelled, start, fresh) = (0.0, ray.origin, true);
                continue;
            }
            if let Some(hit) = catcher {
                // The rest of the path is what is under the shadow.
                before = light.extend(coverage);
                let point = self.point_at(&hit);
                let opacity = self.world.draws[point.draw].material.opacity;
                shadow = Some(Shadow {
                    light: self.catch(&hit, ray.direction, rng, &dice),
                    shade: Vec4::splat(opacity.clamp(0.0, 1.0)),
                });
                ray.origin = offset(point.position, point.face, ray.direction);
                ray.max -= hit.t;
                travelled += hit.t;
                passed += 1;
                continue;
            }
            if finds_lamps {
                light += limit(throughput * self.lamps(&ray, start, travelled, end, density));
            }
            let Some(hit) = hit else {
                if let Some(color) = mirrors {
                    let far = if camera_ray {
                        self.background(ray.direction).0
                    } else {
                        self.sky.radiance(ray.direction)
                    };
                    guide.albedo = color * far.clamp(Vec3::ZERO, Vec3::ONE);
                }
                if camera_ray {
                    let (color, alpha) = self.background(ray.direction);
                    light += throughput * color;
                    coverage += open * alpha;
                } else {
                    let weight = mis(density, self.sky.density(ray.direction));
                    let sky = self.sky.radiance(ray.direction) * env_intensity;
                    light += limit(throughput * sky * weight);
                }
                break;
            };

            let point = self.point_at(&hit);
            let material = &*self.material(&point);
            let (base, alpha) = self.base(&point);
            let entering = point.face.dot(ray.direction) < 0.0;
            if !entering && material.transmission > 0.0 && !material.thin {
                throughput *= (-material.absorption() * hit.t).exp();
            } else {
                throughput *= (-inside.absorption * hit.t).exp();
            }
            let emitted = self.emitted(&point, base, ray.direction);
            let far = travelled + hit.t;
            let fog = if camera_ray && material.fog {
                let distance = (point.position - self.eye).length();
                self.fog.map_or(0.0, |fog| fog.factor(distance))
            } else {
                0.0
            };
            if emitted != Vec3::ZERO {
                let p = self.emitter_density(&hit, far, &point, ray.direction);
                light += limit(throughput * emitted * (alpha * (1.0 - fog) * mis(density, p)));
            }
            // A blended surface lets a part of the paths through.
            let mut passes = material.blending == Blending::Additive
                || (material.is_blended() && rng.next() >= alpha);
            if !passes && material.thin && material.transmission > 0.0 {
                // A pane reflects a part of the light and leaves the rest as it is.
                let part = pane(material, point.face.dot(ray.direction));
                let chance = part.element_sum() / 3.0;
                passes = rng.next() < chance;
                if passes {
                    throughput *= base * part / chance;
                } else if material.film_thickness > 0.0 {
                    throughput *= (1.0 - part) / (1.0 - chance);
                }
            }
            if passes && passed < 64 {
                passed += 1;
                let origin = offset(point.position, point.face, ray.direction);
                ray.max -= hit.t;
                ray.origin = origin;
                travelled = far;
                continue;
            }
            if camera_ray {
                coverage += open;
            }
            ghost = false;
            let mist = self.fog.map_or(Vec3::ZERO, |f| f.color().0) * fog;
            if fog > 0.0 {
                light += throughput * mist;
                throughput *= 1.0 - fog;
            }
            let behind = |c: Vec3| (c * (1.0 - fog) + mist).clamp(Vec3::ZERO, Vec3::ONE);
            if material.shading != Shading::Standard {
                if let Some(color) = mirrors {
                    guide.albedo = color * behind(base + emitted);
                }
                if material.shading == Shading::Normals {
                    light += throughput * (self.normal(&hit, &point) * 0.5 + 0.5);
                }
                break;
            }

            // The rest is in the frame of the shading normal.
            let wo = -ray.direction;
            let face = if point.face.dot(wo) < 0.0 {
                -point.face
            } else {
                point.face
            };
            let mut normal = self.normal(&hit, &point);
            if normal.dot(face) < 0.0 {
                normal = -normal;
            }
            if normal.dot(wo) <= 1e-3 {
                normal = face;
            }
            let mut face = face;
            self.split(material, &mut wave, &mut throughput, rng);
            let mut bsdf = self.bsdf(&point, material, base, entering, wave);
            if let Some(color) = mirrors {
                let color = color * behind(bsdf.base + emitted);
                (guide.albedo, guide.normal) = (color, normal);
                // A mirror shows the surfaces in it.
                mirrors = bsdf.is_mirror().then_some(color);
            }
            if let Some(toon) = material.drawn() {
                let draw = &self.world.draws[point.draw];
                let look = |map: &crate::Texture| {
                    if draw.has_uv {
                        map.sample(point.uv)
                    } else {
                        Vec4::ONE
                    }
                };
                if let Some((color, lighting)) = toon.ink {
                    // Its inside shows, but it has the normal of its mesh.
                    normal = self.normal(&hit, &point);
                    light += limit(throughput * color.0 * (1.0 - lighting));
                    throughput *= color.0 * lighting;
                }
                let drawn = toon.at(base, normal, wo, look);
                let shadows = draw.receive_shadow;
                let env = material.env_intensity;
                let lifted = self.lifted(&hit, face);
                let [lamps, lit] =
                    self.draw(&point, lifted, face, normal, &drawn, shadows, rng, &dice);
                // The rest of the light comes from all around. The drawing itself is not in its way.
                let even = toon.evenness.clamp(0.0, 1.0);
                let scatter = |wi: Vec3| {
                    let p = even / (4.0 * PI) + (1.0 - even) * wi.dot(normal).max(0.0) / PI;
                    (Vec3::splat(p), p)
                };
                let [rest, _] =
                    self.direct(&point, face, shadows, false, env, true, scatter, rng, &dice);
                let color = drawn.base + drawn.sheen();
                light +=
                    limit(throughput * (lamps + drawn.glow() + drawn.sheen() * lit + color * rest));
                if bounce >= self.settings.bounces + drift {
                    break;
                }
                let (which, r) = (rng.next(), rng.next2());
                let direction = if which < even {
                    sampler::sphere(r)
                } else {
                    let (t, b) = basis(normal);
                    let d = sampler::cosine_hemisphere(r);
                    t * d.x + b * d.y + normal * d.z
                };
                // Drawings can be brighter than white. Light must not grow.
                let most = if bounce == 0 { f32::INFINITY } else { 0.95 };
                throughput *= color.min(Vec3::splat(most));
                (density, env_intensity) = (scatter(direction).1, env);
                bounce += 1;
                // The lamps are done.
                (quiet, through, ghost) = (true, true, true);
                mirrors = None;
                if !survives(&mut throughput, bounce, rng) {
                    break;
                }
                ray = Ray {
                    origin: offset(point.position, face, direction),
                    direction,
                    max: f32::INFINITY,
                };
                (travelled, start, fresh) = (0.0, ray.origin, true);
                continue;
            }
            if let Some((along, _)) = point.strand {
                let hair = Hair::new(along, wo, rng.next() * 2.0 - 1.0, base, material.roughness);
                let shadows = self.world.draws[point.draw].receive_shadow;
                let env = material.env_intensity;
                let scatter = |wi: Vec3| hair.eval(wi);
                let [direct, _] =
                    self.direct(&point, face, shadows, true, env, false, scatter, rng, &dice);
                light += limit(throughput * direct);
                (quiet, through) = (false, false);
                mirrors = None;
                if bounce >= self.settings.bounces + drift {
                    break;
                }
                let direction = hair.sample(rng.next(), rng.next2(), rng.next());
                let (f, p) = hair.eval(direction);
                if p <= 0.0 || !p.is_finite() {
                    break;
                }
                throughput *= f / p;
                (density, env_intensity) = (p, env);
                bounce += 1;
                if !survives(&mut throughput, bounce, rng) {
                    break;
                }
                ray = Ray {
                    origin: point.leave(face, direction),
                    direction,
                    max: f32::INFINITY,
                };
                (travelled, start, fresh) = (0.0, ray.origin, true);
                continue;
            }
            let (mut wo, mut point) = (wo, point);
            let (light_below, chance) = bsdf.below(Vec3::Z * wo.dot(normal));
            if chance > 0.0 {
                if rng.next() < chance {
                    // The light comes out somewhere else, in all directions.
                    let Some((exit, color)) = self.walk(&point, normal, face, wo, &bsdf, rng)
                    else {
                        break;
                    };
                    throughput *= color * (light_below / chance);
                    point = exit;
                    // The way in was from outside, so the front of the triangle is outside.
                    face = if entering { point.face } else { -point.face };
                    (normal, wo, bsdf) = (face, face, Bsdf::exit());
                } else {
                    throughput /= 1.0 - chance;
                }
            }
            let (t, b) = self.axes(&hit, material, normal);
            let local = |v: Vec3| Vec3::new(v.dot(t), v.dot(b), v.dot(normal));
            let local_wo = local(wo);
            let scatter = |wi: Vec3| {
                let wi_local = local(wi);
                // A smooth normal and the triangle can disagree about the side.
                if wi.dot(face) * wi_local.z <= 0.0 {
                    (Vec3::ZERO, 0.0)
                } else {
                    bsdf.eval(local_wo, wi_local)
                }
            };

            let shadows = self.world.draws[point.draw].receive_shadow;
            let casts = photons.is_some() && caustics::casts(material);
            let lamps = !(casts && quiet);
            let env = material.env_intensity;
            let [direct, _] = self.direct(
                &point, face, shadows, lamps, env, false, scatter, rng, &dice,
            );
            light += limit(throughput * direct);
            if casts {
                through = true;
            } else {
                // A mirror finds the lamps by itself.
                let collects = bsdf.metalness < 0.5 || bsdf.alpha > 0.1;
                (quiet, through) = (photons.is_some() && collects, false);
                if let Some(photons) = photons
                    && quiet
                {
                    let found = photons.gather(&point, face, normal, scatter);
                    light += limit(throughput * found * inside.scale);
                }
            }

            if bounce >= self.settings.bounces + drift {
                break;
            }
            let Some(sample) = bsdf.sample(local_wo, rng) else {
                break;
            };
            let direction = t * sample.wi.x + b * sample.wi.y + normal * sample.wi.z;
            if direction.dot(face) * sample.wi.z <= 0.0 {
                break;
            }
            throughput *= sample.weight;
            density = sample.density;
            if sample.wi.z < 0.0 && material.transmission > 0.0 && !material.thin {
                inside = if entering {
                    Medium::of(material)
                } else {
                    Medium::AIR
                };
            }
            env_intensity = material.env_intensity;
            bounce += 1;
            if !survives(&mut throughput, bounce, rng) {
                break;
            }
            ray = Ray {
                origin: offset(point.position, face, direction),
                direction,
                max: f32::INFINITY,
            };
            (travelled, start, fresh) = (0.0, ray.origin, true);
        }
        let light = light.extend(coverage);
        // Black over what is under the shadow.
        let shadow = shadow.map(|shadow| {
            let under = light - before;
            let opacity = shadow.shade.x;
            Shadow {
                shade: (-under.truncate()).extend(1.0 - before.w - under.w) * opacity,
                ..shadow
            }
        });
        (light, guide, shadow.filter(|s| s.shade.is_finite()))
    }

    /// The light that comes straight from the lamps and the sky, scattered to the viewer, and
    /// what it is without anything in the way.
    /// `scatter` gives `f · cos` for a direction and its density in the other strategy. `lamps`
    /// is false where photons bring the light of the suns, bulbs and spots.
    #[allow(clippy::too_many_arguments)]
    fn direct(
        &self,
        point: &Point,
        face: Vec3,
        shadows: bool,
        lamps: bool,
        env_intensity: f32,
        ghost: bool,
        scatter: impl Fn(Vec3) -> (Vec3, f32),
        rng: &mut Rng,
        dice: &Dice,
    ) -> [Vec3; 2] {
        let mut sum = [Vec3::ZERO; 2];
        let visible = |direction: Vec3, distance: f32| {
            if !shadows {
                return Vec3::ONE;
            }
            self.visibility(
                &Ray {
                    origin: point.leave(face, direction),
                    direction,
                    max: distance,
                },
                dice,
                ghost,
            )
        };
        let mut add = |lit: Vec3, direction: Vec3, distance: f32| {
            let lit = lit * self.clearness(point.position, direction, distance);
            if lit != Vec3::ZERO {
                sum[0] += lit * visible(direction, distance);
                sum[1] += lit;
            }
        };
        for light in &self.lights.direct {
            let lamp = View::new(light, point.position);
            let direction = lamp.sample(rng.next2());
            if !lamps {
                continue;
            }
            let (f, other) = scatter(direction);
            let lit = f * lamp.color * mis(lamp.density(), other);
            add(lit, direction, lamp.distance);
        }

        if !self.emitter_choice.is_empty() {
            let (index, p, _) = self.emitter_choice.sample(rng.next());
            let emitter = &self.emitters[index];
            let hit = Hit {
                t: 0.0,
                triangle: emitter.triangle,
                uv: triangle(rng.next2()),
            };
            let target = self.point_at(&hit);
            let to = target.position - point.position;
            let distance = to.length();
            let direction = to / distance.max(1e-12);
            let cos = target.face.dot(direction).abs();
            if cos > 1e-6 && distance > 1e-6 {
                let p = p / emitter.area * distance * distance / cos;
                let (base, alpha) = self.base(&target);
                let emitted = self.emitted(&target, base, direction) * alpha;
                let (f, other) = scatter(direction);
                let lit = f * emitted * (mis(p, other) / p);
                add(lit, direction, distance * (1.0 - 1e-3));
            }
        }

        if !self.haze.choice.is_empty() {
            let (which, u) = (rng.next(), rng.next2());
            if let Some((direction, along, light, p)) = self.haze.sample(point.position, which, u) {
                let (f, other) = scatter(direction);
                add(
                    f * light * (mis(p, other) / p),
                    direction,
                    along * (1.0 - 1e-3),
                );
            }
        }

        if self.sky.is_sampled() {
            let (direction, p) = self.sky.sample(rng.next2());
            let (f, other) = scatter(direction);
            if f != Vec3::ZERO && p > 0.0 {
                let sky = self.sky.radiance(direction) * env_intensity;
                let lit = f * sky * (mis(p, other) / p);
                add(lit, direction, f32::INFINITY);
            }
        }
        sum
    }

    /// Follows light under the surface until it comes out of the same mesh (Chiang 2016). Returns
    /// where that is, and the part of each color that is left.
    fn walk(
        &self,
        point: &Point,
        normal: Vec3,
        face: Vec3,
        wo: Vec3,
        bsdf: &Bsdf,
        rng: &mut Rng,
    ) -> Option<(Point, Vec3)> {
        let material = self.world.draws[point.draw].material;
        let (density, albedo) = scattering(bsdf.base, material.subsurface_radius);
        // Light bends on its way in, as in glass.
        let (t, b) = basis(normal);
        let local = Vec3::new(wo.dot(t), wo.dot(b), wo.dot(normal));
        let d = bsdf.enter(local, material.ior, rng.next2());
        let mut direction = t * d.x + b * d.y + normal * d.z;
        if direction.dot(face) >= 0.0 {
            return None;
        }
        let mut origin = offset(point.position, face, direction);
        let mut left = Vec3::ONE;
        let mut quick = rng.quick();
        for _ in 0..256 {
            // The colors spread differently. Each step follows one of them.
            let weights = left * albedo;
            let chances = weights / weights.element_sum().max(1e-20);
            let u = quick.next2();
            let which = usize::from(u.x >= chances.x) + usize::from(u.x >= chances.x + chances.y);
            let step = -(1.0 - u.y).ln() / density[which];
            let ray = Ray {
                origin,
                direction,
                max: step,
            };
            let same = |triangle: u32| self.world.tris[triangle as usize].draw == point.draw as u32;
            if let Some(hit) = self.bvh.intersect(&ray, same) {
                let through = (-density * hit.t).exp();
                left *= through / chances.dot(through).max(1e-20);
                return left.is_finite().then(|| (self.point_at(&hit), left));
            }
            let through = (-density * step).exp() * density;
            left *= albedo * through / chances.dot(through).max(1e-20);
            let max = left.max_element();
            if max < 1.0 {
                if quick.next2().x >= max {
                    return None;
                }
                left /= max;
            }
            origin += direction * step;
            direction = sampler::sphere(quick.next2());
        }
        None
    }

    /// The light of the lamps and suns on a drawing: what it makes of the colors, and all of it.
    /// Shadows of drawings leave the color in the shade. Those of other things also take that.
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        point: &Point,
        lifted: Vec3,
        face: Vec3,
        normal: Vec3,
        drawn: &Drawn,
        shadows: bool,
        rng: &mut Rng,
        dice: &Dice,
    ) -> [Vec3; 2] {
        let ink = (self.world.draws[point.draw].material.toon.as_ref())
            .is_some_and(|toon| toon.ink.is_some());
        let mut sum = [Vec3::ZERO; 2];
        for light in &self.lights.direct {
            let lamp = View::new(light, point.position);
            let direction = lamp.sample(rng.next2());
            if lamp.color == Vec3::ZERO {
                continue;
            }
            let lit = drawn.lit(direction.dot(normal));
            let (mut near, mut far) = (Vec3::ONE, Vec3::ONE);
            if shadows {
                let ray = Ray {
                    origin: offset(lifted, face, direction),
                    direction,
                    max: lamp.distance,
                };
                // A side that looks away is lit as far as the edge says.
                if !ink && lit > 0.0 && direction.dot(face) > 0.0 {
                    near = self.visibility(&ray, dice, false);
                }
                far = if ink || near != Vec3::ONE || direction.dot(face) <= 0.0 {
                    self.visibility(&ray, dice, true)
                } else {
                    near
                };
            }
            let clear = self.clearness(point.position, direction, lamp.distance);
            let color = lamp.color * far * (clear / PI);
            sum[0] += color * (drawn.shade + (drawn.base - drawn.shade) * near * lit);
            sum[1] += color;
        }
        sum
    }

    /// The light of the lamps that a bounced ray meets before `end`. The ray bounced at `start`
    /// with `density`, and came `travelled` meters since.
    fn lamps(&self, ray: &Ray, start: Vec3, travelled: f32, end: f32, density: f32) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for light in &self.lights.direct {
            let lamp = View::new(light, start);
            let within = if lamp.distance.is_finite() {
                lamp.distance > travelled && lamp.distance <= travelled + end
            } else {
                end == f32::INFINITY
            };
            if within && lamp.is_met(ray.direction) {
                let p = lamp.density();
                sum += lamp.color * (p * mis(density, p));
            }
        }
        sum
    }

    /// The part of the light that gets through the air.
    fn clearness(&self, origin: Vec3, direction: Vec3, distance: f32) -> f32 {
        (self.air.as_ref()).map_or(1.0, |air| air::clearness(air, origin, direction, distance))
    }

    /// The part of the light that gets through what lies on the ray. Drawings, with the unlit things
    /// in them, do not count for a `ghost`.
    fn visibility(&self, ray: &Ray, dice: &Dice, ghost: bool) -> Vec3 {
        let clear = self.haze.clearness(ray, ray.max);
        let mut light = Vec3::splat(clear);
        self.bvh.traverse(ray, |hit| {
            let draw = &self.world.draws[self.world.tris[hit.triangle as usize].draw as usize];
            let material = draw.material;
            if !draw.cast_shadow
                || material.blending == Blending::Additive
                || (ghost && (material.drawn().is_some() || material.shading == Shading::Unlit))
            {
                return None;
            }
            if material.is_blended() {
                light *= 1.0 - self.base(&self.point_at(&hit)).1;
                if light.max_element() > 1e-3 {
                    return None;
                }
            }
            if material.thin && material.transmission > 0.0 {
                let point = self.point_at(&hit);
                let (base, _) = self.base(&point);
                light *= base * pane(&self.material(&point), point.face.dot(ray.direction));
                if light.max_element() > 1e-3 {
                    return None;
                }
            }
            light = Vec3::ZERO;
            Some(0.0)
        });
        if light != Vec3::ZERO {
            light *= self.through_smoke(ray, dice);
        }
        light
    }

    /// The part of the light that gets through the smoke on a ray.
    fn through_smoke(&self, ray: &Ray, dice: &Dice) -> f32 {
        let clear = |v: &Volume| v.clearness(ray.origin, ray.direction, ray.max, dice);
        self.volumes.iter().map(clear).product()
    }

    fn background(&self, direction: Vec3) -> (Vec3, f32) {
        match self.background {
            Background::Transparent => (Vec3::ZERO, 0.0),
            Background::Color(color) => (color.0, 1.0),
            Background::Environment { blur } if *blur > 0.0 => {
                (self.sky.blurred(direction, *blur), 1.0)
            }
            Background::Environment { .. } => (self.sky.radiance(direction), 1.0),
        }
    }

    fn is_culled(&self, triangle: u32, direction: Vec3) -> bool {
        let tri = &self.world.tris[triangle as usize];
        let side = self.world.draws[tri.draw as usize].material.side;
        if side == Side::Double {
            return false;
        }
        let [a, b, c] = tri.v.map(|i| self.world.streams.pos[i as usize]);
        let front = (b - a).cross(c - a).dot(direction) < 0.0;
        front != (side == Side::Front)
    }

    /// Whether bounced light passes a triangle: outlines are only for the camera, and a `ghost`
    /// passes all drawings.
    fn is_lost(&self, triangle: u32, ghost: bool) -> bool {
        let draw = self.world.tris[triangle as usize].draw;
        let toon = self.world.draws[draw as usize].material.drawn();
        toon.is_some_and(|toon| ghost || toon.ink.is_some())
    }

    /// The place of a hit on the round shape that the normals of its triangle belong to. Shadows
    /// from there do not show the corners of the mesh, which a hard edge of a drawing would.
    /// After J. Hanika, "Hacking the Shadow Terminator".
    fn lifted(&self, hit: &Hit, face: Vec3) -> Vec3 {
        let tri = &self.world.tris[hit.triangle as usize];
        let s = &self.world.streams;
        let corners = tri.v.map(|i| s.pos[i as usize]);
        let w = [1.0 - hit.uv.x - hit.uv.y, hit.uv.x, hit.uv.y];
        let place = corners[0] * w[0] + corners[1] * w[1] + corners[2] * w[2];
        if self.world.draws[tri.draw as usize].material.flat_shading {
            return place;
        }
        let mut lift = Vec3::ZERO;
        for i in 0..3 {
            let n = s.nrm[tri.v[i] as usize].normalize_or_zero();
            let n = if n.dot(face) < 0.0 { -n } else { n };
            lift -= n * ((place - corners[i]).dot(n).min(0.0) * w[i]);
        }
        place + lift
    }

    /// The point of a hit, exactly on its triangle.
    fn point_at(&self, hit: &Hit) -> Point {
        let tri = &self.world.tris[hit.triangle as usize];
        let [a, b, c] = tri.v.map(|i| i as usize);
        let s = &self.world.streams;
        let w = Vec3::new(1.0 - hit.uv.x - hit.uv.y, hit.uv.x, hit.uv.y);
        let (pa, pb, pc) = (s.pos[a], s.pos[b], s.pos[c]);
        let material = self.world.draws[tri.draw as usize].material;
        let strand = material.hair.then(|| {
            let (e1, e2) = (pb - pa, pc - pa);
            let (_, along) = uv_directions(e1, e2, s.uv[b] - s.uv[a], s.uv[c] - s.uv[a]);
            // The side that goes around the hair is as long as the way through it.
            let width = [(a, b), (b, c), (a, c)]
                .into_iter()
                .filter(|(i, k)| (s.uv[*i].y - s.uv[*k].y).abs() < 1e-6)
                .map(|(i, k)| s.pos[i].distance(s.pos[k]))
                .fold(0.0, f32::max);
            (along.normalize_or(Vec3::Y), width)
        });
        let mut uv = s.uv[a] * w.x + s.uv[b] * w.y + s.uv[c] * w.z;
        let mut turn = Vec2::X;
        if let Some(toon) = material.drawn().filter(|t| t.moves()) {
            (uv, turn) = toon.place(uv);
        }
        Point {
            strand,
            turn,
            position: pa * w.x + pb * w.y + pc * w.z,
            face: (pb - pa).cross(pc - pa).normalize_or(Vec3::Y),
            uv,
            color: s.col[a] * w.x + s.col[b] * w.y + s.col[c] * w.z,
            draw: tri.draw as usize,
        }
    }

    /// The material at a point, with the maps of its numbers.
    fn material(&self, point: &Point) -> Cow<'s, Material> {
        let draw = &self.world.draws[point.draw];
        if draw.has_uv && !draw.material.value_maps.is_empty() {
            Cow::Owned(draw.material.at(point.uv))
        } else {
            Cow::Borrowed(draw.material)
        }
    }

    /// The base color and the opacity.
    fn base(&self, point: &Point) -> (Vec3, f32) {
        let draw = &self.world.draws[point.draw];
        let material = draw.material;
        let mut color = material.color.0.extend(material.opacity);
        if draw.has_color {
            color *= point.color;
        }
        if draw.has_uv
            && let Some(map) = &material.map
        {
            color *= map.sample(point.uv);
        }
        let alpha = if material.is_blended() { color.w } else { 1.0 };
        (color.truncate(), alpha.clamp(0.0, 1.0))
    }

    /// The light that the point sends against `direction`.
    fn emitted(&self, point: &Point, base: Vec3, direction: Vec3) -> Vec3 {
        let draw = &self.world.draws[point.draw];
        let material = draw.material;
        let mut light = material.emissive.0 * material.emissive_intensity;
        if draw.has_uv
            && light != Vec3::ZERO
            && let Some(map) = &material.emissive_map
        {
            light *= map.sample(point.uv).truncate();
        }
        if material.shading == Shading::Unlit {
            light += base;
        }
        let front = point.face.dot(direction) < 0.0;
        let shines = match material.side {
            Side::Double => true,
            Side::Front => front,
            Side::Back => !front,
        };
        if shines { light } else { Vec3::ZERO }
    }

    /// The density with which [`Tracer::direct`] picks the emitter at a hit from a point at
    /// `distance`.
    fn emitter_density(&self, hit: &Hit, distance: f32, point: &Point, direction: Vec3) -> f32 {
        let index = self.emitter_of[hit.triangle as usize];
        let Some(emitter) = self.emitters.get(index as usize) else {
            return 0.0;
        };
        let cos = point.face.dot(direction).abs().max(1e-6);
        self.emitter_choice.probability(index as usize) / emitter.area * distance * distance / cos
    }

    /// The shading normal with the normal map.
    fn normal(&self, hit: &Hit, point: &Point) -> Vec3 {
        let draw = &self.world.draws[point.draw];
        let material = draw.material;
        let [a, b, c] = self.world.tris[hit.triangle as usize].v.map(|i| i as usize);
        let s = &self.world.streams;
        let mut normal = if material.flat_shading {
            point.face
        } else {
            let w = Vec3::new(1.0 - hit.uv.x - hit.uv.y, hit.uv.x, hit.uv.y);
            (s.nrm[a] * w.x + s.nrm[b] * w.y + s.nrm[c] * w.z).normalize_or(point.face)
        };
        let mut slope = Vec2::ZERO;
        for (map, most) in draw.bumps() {
            // Half a texel to each side.
            let step = 0.5 / (map.repeat * Vec2::new(map.width as f32, map.height as f32)).abs();
            let height = |d: Vec2| map.height(point.uv + d) * most;
            let (u, v) = (Vec2::new(step.x, 0.0), Vec2::new(0.0, step.y));
            slope += Vec2::new(
                (height(u) - height(-u)) / (2.0 * step.x),
                (height(v) - height(-v)) / (2.0 * step.y),
            );
        }
        if slope != Vec2::ZERO {
            let edges = (s.pos[b] - s.pos[a], s.pos[c] - s.pos[a]);
            let sides = (s.uv[b] - s.uv[a], s.uv[c] - s.uv[a]);
            normal = bump(normal, edges, sides, slope);
        }
        if draw.has_uv
            && let Some(map) = &material.normal_map
        {
            let (du, dv) = uv_directions(
                s.pos[b] - s.pos[a],
                s.pos[c] - s.pos[a],
                turned(s.uv[b] - s.uv[a], point.turn),
                turned(s.uv[c] - s.uv[a], point.turn),
            );
            return bend(normal, du, dv, map.sample(point.uv), material.normal_scale);
        }
        normal
    }

    /// The axes along the surface. Highlights on brushed metal are long along the first one.
    fn axes(&self, hit: &Hit, material: &Material, normal: Vec3) -> (Vec3, Vec3) {
        let plain = basis(normal);
        if material.anisotropy <= 0.0 {
            return plain;
        }
        let [a, b, c] = self.world.tris[hit.triangle as usize].v.map(|i| i as usize);
        let s = &self.world.streams;
        let (du, _) = uv_directions(
            s.pos[b] - s.pos[a],
            s.pos[c] - s.pos[a],
            s.uv[b] - s.uv[a],
            s.uv[c] - s.uv[a],
        );
        let along = (du - normal * normal.dot(du)).normalize_or(plain.0);
        let (sin, cos) = material.anisotropy_rotation.sin_cos();
        let t = along * cos + normal.cross(along) * sin;
        (t, normal.cross(t))
    }

    /// Gives a path its wavelength where it meets glass that splits light.
    fn split(&self, material: &Material, wave: &mut f32, light: &mut Vec3, rng: &mut Rng) {
        let splits = material.dispersion > 0.0 && material.transmission > 0.0 && !material.thin;
        if splits && *wave == 0.0 {
            let color;
            (*wave, color) = thin_film::split(rng.next());
            *light *= color;
        }
    }

    /// `wave` is the wavelength of the light in nanometers, 0 for all of them.
    fn bsdf(
        &self,
        point: &Point,
        material: &Material,
        base: Vec3,
        entering: bool,
        wave: f32,
    ) -> Bsdf {
        let draw = &self.world.draws[point.draw];
        let (mut metalness, mut roughness) = (material.metalness, material.roughness);
        if draw.has_uv
            && let Some(map) = &material.metal_rough_map
        {
            let texel = map.sample(point.uv);
            roughness *= texel.y;
            metalness *= texel.z;
        }
        let bsdf = Bsdf::new(
            base,
            metalness,
            roughness,
            material.specular,
            material.ior,
            material.clearcoat,
            material.clearcoat_roughness,
        );
        let mut bsdf = bsdf;
        if material.sheen > 0.0 {
            bsdf = bsdf.with_sheen(
                material.sheen_color.0 * material.sheen,
                material.sheen_roughness,
            );
        }
        bsdf.subsurface = material.subsurface.clamp(0.0, 1.0);
        bsdf = bsdf
            .with_marks(material.anisotropy)
            .with_film(material.film_thickness, material.film_ior);
        if material.transmission <= 0.0 {
            return bsdf;
        }
        if material.thin {
            // What a pane does not let through is its reflection.
            let mirror = Bsdf::new(Vec3::ONE, 1.0, roughness, 0.0, 1.5, 0.0, 0.0);
            return if material.transmission >= 1.0 {
                mirror
            } else {
                bsdf
            };
        }
        let ior = if wave > 0.0 && material.dispersion > 0.0 {
            thin_film::dispersed(material.ior, material.dispersion, wave)
        } else {
            material.ior
        };
        bsdf.with_glass(material.transmission, ior, entering)
    }
}

/// Paths that carry little light end early, and the others make up for them.
fn survives(throughput: &mut Vec3, bounce: u32, rng: &mut Rng) -> bool {
    if bounce <= 2 {
        return true;
    }
    let survival = throughput.max_element().min(0.95);
    if rng.next() >= survival {
        return false;
    }
    *throughput /= survival;
    true
}

/// The density of the matter under the skin, and the part of the light that it scatters on
/// instead of taking it away, so that the surface as a whole has the color `color` (d'Eon, "A
/// Hitchhiker's Guide to Multiple Scattering", eq. 53.7).
fn scattering(color: Vec3, radius: Vec3) -> (Vec3, Vec3) {
    let c = color.clamp(Vec3::ZERO, Vec3::ONE);
    let root = (9.59217 + c * (41.6808 + c * 17.7126)).powf(0.5);
    let s = 4.20863 * c - root + 4.09712;
    let albedo = (1.0 - s * s).clamp(Vec3::splat(1e-4), Vec3::splat(0.999_999));
    (1.0 / radius.max(Vec3::splat(1e-6)), albedo)
}

/// The part of the light that a thin pane lets through. Between its two sides light goes to and
/// fro.
fn pane(material: &Material, cos: f32) -> Vec3 {
    let amount = material.transmission.clamp(0.0, 1.0);
    if material.film_thickness > 0.0 {
        // As in a bubble, the film is all there is.
        let ior = material.film_ior.clamp(1.0, 3.0);
        let film = thin_film::reflectance(
            cos.abs(),
            material.film_thickness,
            ior,
            Vec3::ONE,
            Vec3::ZERO,
        );
        return (1.0 - film) * amount;
    }
    let once = fresnel(cos.abs(), material.ior.clamp(1.01, 3.0));
    let reflected = 2.0 * once / (1.0 + once);
    Vec3::splat((1.0 - reflected) * amount)
}

/// Bends a normal by the slope of a height along U and V. `edges` are those of the triangle, and
/// `sides` the same in texture coordinates.
fn bump(normal: Vec3, edges: (Vec3, Vec3), sides: (Vec2, Vec2), slope: Vec2) -> Vec3 {
    let det = sides.0.perp_dot(sides.1);
    let along_u = (edges.0 * sides.1.y - edges.1 * sides.0.y) / det;
    let along_v = (edges.1 * sides.0.x - edges.0 * sides.1.x) / det;
    let area = along_u.cross(along_v).dot(normal);
    let up = (along_v.cross(normal) * slope.x + normal.cross(along_u) * slope.y) / area;
    let bent = (normal - up).normalize_or(normal);
    if bent.is_finite() { bent } else { normal }
}

/// Moves a point off its surface to the side that `direction` goes, by more than the error of
/// its position (Wächter and Binder 2019).
fn offset(p: Vec3, face: Vec3, direction: Vec3) -> Vec3 {
    let n = if face.dot(direction) < 0.0 {
        -face
    } else {
        face
    };
    let shift = |p: f32, n: f32| {
        if p.abs() < 1.0 / 32.0 {
            return p + n / 65536.0;
        }
        let steps = (256.0 * n) as i32;
        f32::from_bits((p.to_bits() as i32 + if p < 0.0 { -steps } else { steps }) as u32)
    };
    Vec3::new(shift(p.x, n.x), shift(p.y, n.y), shift(p.z, n.z))
}
