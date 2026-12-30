//! Path traced frames of a film that do not flicker.
//!
//! Each frame has a little error left, and another one than the frame before. This file
//! follows each point of the surfaces through the neighboring frames, and takes the mean of
//! what they show there.

use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use glam::{Mat4, Vec2, Vec3, Vec4};
use rayon::prelude::*;

use super::{Lens, Traced};
use crate::render::plan::Plan;
use crate::render::shutter_offsets;
use crate::{Camera, PathTracing, Renderer, Scene};

/// How many frames before and after a frame help it.
const REACH: usize = 2;

/// How many frames of `bytes` each are kept. Exports render parts of a film at the same time,
/// with several threads for each part, and each part needs its own neighbors.
fn kept(bytes: usize) -> usize {
    let most = (rayon::current_num_threads() * 4).clamp(16, 96);
    // About 4 GB in all.
    most.min(((4 << 30) / bytes.max(1)).max(16))
}

/// A difference in brightness of this part is a change of the picture and not an error.
const TOLERANCE: f32 = 0.12;

/// A path traced shot of a film, without flicker.
///
/// Frames that [`Renderer::render`] path traces one by one shimmer a little, because each has
/// other errors. A shot looks at the frames before and after, follows the surfaces, and
/// evens the errors out. Each frame is traced once and kept while its neighbors need it.
///
/// Keep the shot in the struct of the video, one for each camera take. Grain gets its seed
/// from the frame.
///
/// ```rust,ignore
/// // in the constructor: 4 seconds with 24 frames per second
/// let shot = TracedShot::new(renderer.path_traced(PathTracing::samples(64)), 0..96);
///
/// // in render_frame
/// let image = shot.render(frame.index, |index| self.pose(index as f32 / 24.0));
/// ```
#[derive(Debug)]
pub struct TracedShot {
    renderer: Renderer,
    frames: Range<usize>,
    /// The frames by index, the last used one at the end.
    cache: Mutex<Vec<(usize, Arc<OnceLock<Still>>)>>,
    /// The triangles of the last frame.
    last: Mutex<Arc<Vec<[u32; 3]>>>,
}

/// A frame before it knows its neighbors.
#[derive(Debug)]
struct Still {
    /// Premultiplied linear light, divided by `color`.
    light: Vec<Packed>,
    /// The colors of the surfaces. Without them the light is smooth, so taking it from between
    /// the pixels of another frame does not blur textures.
    color: Vec<Packed>,
    /// Triangle, barycentric weights and distance of the surface in the middle of each pixel.
    hits: Vec<Hit>,
    positions: Vec<Vec3>,
    /// The frames of a shot share them, as long as they do not change.
    triangles: Arc<Vec<[u32; 3]>>,
    copies: Vec<Placed>,
    lens: Lens,
}

impl Still {
    fn bytes(&self) -> usize {
        size_of_val(&*self.light)
            + size_of_val(&*self.color)
            + size_of_val(&*self.hits)
            + size_of_val(&*self.positions)
            + size_of_val(&*self.copies)
    }
}

/// Four numbers with 16 bits each. A frame of 1080p takes 66 MB with them.
#[derive(Debug, Clone, Copy)]
struct Packed([half::f16; 4]);

impl Packed {
    fn new(v: Vec4) -> Self {
        Self(v.to_array().map(half::f16::from_f32))
    }

    fn get(self) -> Vec4 {
        Vec4::from_array(self.0.map(half::f16::to_f32))
    }
}

/// A copy that shares its triangles with others.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Placed {
    /// From the space of the triangles to world space.
    pub matrix: Mat4,
    /// The number of its first triangle when the triangles of all copies are counted.
    pub start: u32,
    /// Its first triangle in the list that all copies share.
    pub first: u32,
}

/// The surface in the middle of a pixel. `triangle` is `u32::MAX` for the background.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Hit {
    pub triangle: u32,
    pub weights: Vec2,
    pub distance: f32,
}

impl Hit {
    pub const NONE: Self = Self {
        triangle: u32::MAX,
        weights: Vec2::ZERO,
        distance: 0.0,
    };
    /// A surface that has no number, because there are too many triangles.
    pub const LOST: Self = Self {
        triangle: 0x3fff_fffe,
        ..Self::NONE
    };
}

impl TracedShot {
    /// A shot of the frames `frames`, for example `0..96`. Frames outside it, such as those
    /// after a cut, do not mix into it. A renderer without path tracing gets the default
    /// settings.
    pub fn new(renderer: Renderer, frames: Range<usize>) -> Self {
        let settings = renderer.path_tracing.unwrap_or_default();
        Self {
            renderer: renderer.path_traced(settings),
            frames,
            cache: Mutex::default(),
            last: Mutex::default(),
        }
    }

    /// Renders the frame `index` into an image for `<image href>`. `pose` makes the scene and
    /// the camera of any frame of the shot. It has to give the same for the same index.
    pub fn render(
        &self,
        index: usize,
        pose: impl Fn(usize) -> (Scene, Camera),
    ) -> fframes_media::ImageData<'static> {
        let plan = Plan::new(&self.renderer);
        if plan.alone {
            let (scene, camera) = pose(index);
            return plan.renderer.render_now(&[(&scene, &camera)], index);
        }
        let light = self.light(&plan.renderer, index, &|index| vec![pose(index)]);
        plan.renderer.finish(light).into_image()
    }

    /// [`TracedShot::render`] with motion blur, see [`Renderer::render_motion_blur`]. `pose`
    /// makes the frame `index` at `offset` in the shutter time, `-0.5..0.5`. The moments share
    /// the samples of the frame.
    ///
    /// ```rust,ignore
    /// // The shutter is open for half of the time of a frame.
    /// let image = shot.render_motion_blur(frame.index, 16, |index, offset| {
    ///     self.pose((index as f32 + offset * 0.5) / 24.0)
    /// });
    /// ```
    pub fn render_motion_blur(
        &self,
        index: usize,
        moments: usize,
        pose: impl Fn(usize, f32) -> (Scene, Camera),
    ) -> fframes_media::ImageData<'static> {
        let plan = Plan::new(&self.renderer);
        let moments = moments.min(plan.moments);
        if plan.alone {
            let moments: Vec<_> = shutter_offsets(moments).map(|o| pose(index, o)).collect();
            let moments: Vec<_> = moments.iter().map(|(s, c)| (s, c)).collect();
            return plan.renderer.render_now(&moments, index);
        }
        let light = self.blurred(&plan.renderer, index, moments, pose);
        plan.renderer.finish(light).into_image()
    }

    /// [`TracedShot::render`] into linear light, before exposure, bloom and tone mapping.
    pub fn render_linear(
        &self,
        index: usize,
        pose: impl Fn(usize) -> (Scene, Camera),
    ) -> crate::LinearPixels {
        self.linear(self.light(&self.renderer, index, &|index| vec![pose(index)]))
    }

    /// [`TracedShot::render_motion_blur`] into linear light, before exposure, bloom and tone
    /// mapping.
    pub fn render_motion_blur_linear(
        &self,
        index: usize,
        moments: usize,
        pose: impl Fn(usize, f32) -> (Scene, Camera),
    ) -> crate::LinearPixels {
        self.linear(self.blurred(&self.renderer, index, moments, pose))
    }

    fn blurred(
        &self,
        renderer: &Renderer,
        index: usize,
        moments: usize,
        pose: impl Fn(usize, f32) -> (Scene, Camera),
    ) -> Vec<Vec4> {
        self.light(renderer, index, &|index| {
            let moment = |offset| pose(index, offset);
            shutter_offsets(moments).map(moment).collect()
        })
    }

    fn linear(&self, light: Vec<Vec4>) -> crate::LinearPixels {
        crate::LinearPixels {
            width: self.renderer.width,
            height: self.renderer.height,
            rgba: light.into_iter().map(|p| p.to_array()).collect(),
        }
    }

    fn light(
        &self,
        renderer: &Renderer,
        index: usize,
        pose: &impl Fn(usize) -> Vec<(Scene, Camera)>,
    ) -> Vec<Vec4> {
        let still = self.still(renderer, index, pose);
        let first = index.saturating_sub(REACH).max(self.frames.start);
        let last = (index + REACH).min(self.frames.end.saturating_sub(1));
        let others: Vec<_> = (first..=last)
            .filter(|&other| other != index)
            .map(|other| self.still(renderer, other, pose))
            .collect();
        let still = traced(&still);
        let others: Vec<&Still> = others
            .iter()
            .map(|other| traced(other))
            // Another number of triangles is another scene.
            .filter(|other| {
                other.triangles.len() == still.triangles.len()
                    && other.copies.len() == still.copies.len()
            })
            .collect();
        (0..still.light.len())
            .into_par_iter()
            .map(|pixel| even(still, &others, pixel))
            .collect()
    }

    /// The same triangles from another frame, or these.
    fn shared(&self, triangles: Vec<[u32; 3]>) -> Arc<Vec<[u32; 3]>> {
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        if **last != triangles {
            *last = Arc::new(triangles);
        }
        last.clone()
    }

    /// The frame `index`, traced now if it is not there.
    fn still(
        &self,
        renderer: &Renderer,
        index: usize,
        pose: &impl Fn(usize) -> Vec<(Scene, Camera)>,
    ) -> Arc<OnceLock<Still>> {
        let entry = {
            let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            let entry = match cache.iter().position(|(i, _)| *i == index) {
                Some(at) => cache.remove(at),
                None => (index, Arc::default()),
            };
            cache.push(entry.clone());
            let bytes = cache
                .iter()
                .find_map(|(_, still)| still.get().map(Still::bytes));
            while cache.len() > kept(bytes.unwrap_or(0)) {
                cache.remove(0);
            }
            entry.1
        };
        // Other threads that need the frame wait here. The cache is free in the meantime.
        entry.get_or_init(|| {
            let moments = pose(index);
            // The surfaces are followed from the middle of the time that the shutter is open.
            let camera = moments[moments.len() / 2].1;
            let moments: Vec<(&Scene, &Camera)> = moments.iter().map(|(s, c)| (s, c)).collect();
            let r = renderer;
            let settings = seeded(r, index);
            let (width, height) = (r.width as usize, r.height as usize);
            let Traced {
                mut light,
                albedo: mut color,
                hits,
                positions,
                triangles,
                copies,
                ..
            } = super::trace(&moments, (width, height), &settings, r.gpu);
            let (light, color) = super::turns::on_all(|| {
                (light.par_iter_mut().zip(&mut color)).for_each(|(light, color)| {
                    // Reflections do not have the color of a dark surface.
                    *color = (color.truncate().max(Vec3::ZERO) + 0.05).extend(1.0);
                    *light /= *color;
                });
                let pack = |v: &[Vec4]| v.par_iter().map(|p| Packed::new(*p)).collect();
                (pack(&light), pack(&color))
            });
            let triangles = self.shared(triangles);
            Still {
                light,
                color,
                hits,
                positions,
                triangles,
                copies,
                lens: Lens::new(&camera, width, height),
            }
        });
        entry
    }
}

/// The settings of a frame, which has grain of its own.
fn seeded(renderer: &Renderer, index: usize) -> PathTracing {
    let mut settings = renderer.path_tracing.unwrap_or_default();
    settings.seed ^= (index as u32).wrapping_mul(0x9e37_79b9);
    settings
}

impl Renderer {
    /// A frame of a shot without its neighbors.
    fn render_now(
        &self,
        moments: &[(&Scene, &Camera)],
        index: usize,
    ) -> fframes_media::ImageData<'static> {
        let mut renderer = self.clone();
        if renderer.path_tracing.is_some() {
            renderer.path_tracing = Some(seeded(self, index));
        }
        renderer.image(moments)
    }
}

fn traced(entry: &OnceLock<Still>) -> &Still {
    entry
        .get()
        .expect("`TracedShot::still` returns frames that are traced")
}

/// The light of a pixel, evened out with the same place in the other frames.
fn even(still: &Still, others: &[&Still], pixel: usize) -> Vec4 {
    let own = still.light[pixel].get();
    let color = still.color[pixel].get();
    let hit = still.hits[pixel];
    let width = still.lens.size.x as usize;
    let center = Vec2::new((pixel % width) as f32, (pixel / width) as f32) + 0.5;
    let (mut sum, mut total) = (own, 1.0);
    let known = hit.triangle != Hit::LOST.triangle;
    for other in others.iter().filter(|_| known) {
        // Where the point is in the other frame. The background is infinitely far away.
        let (place, target) = if hit.triangle == u32::MAX {
            let direction = still.lens.center_ray(center).direction;
            (other.lens.project_direction(direction), None)
        } else {
            let point = other.point(&hit);
            (other.lens.project(point), Some(point))
        };
        let Some(place) = place else {
            continue;
        };
        let Some(light) = other.sample(place, target) else {
            continue;
        };
        // Reflections and moving shadows do not follow the surface. They differ clearly.
        let scale = own.truncate().max(light.truncate()).element_sum() / 3.0
            + 0.02 / color.truncate().max_element();
        let difference = (own - light).abs().max_element() / (scale * TOLERANCE);
        let weight = (-difference * difference).exp();
        sum += light * weight;
        total += weight;
    }
    sum / total * color
}

impl Still {
    /// The place of a surface point of another frame in this one.
    fn point(&self, hit: &Hit) -> Vec3 {
        let [a, b, c] = self.corners(hit.triangle);
        a + (b - a) * hit.weights.x + (c - a) * hit.weights.y
    }

    /// The corners of a triangle in world space.
    fn corners(&self, triangle: u32) -> [Vec3; 3] {
        let corners = |i: u32| self.triangles[i as usize].map(|i| self.positions[i as usize]);
        // The last copy that starts at the triangle or before it.
        match self.copies.partition_point(|c| c.start <= triangle) {
            0 => corners(triangle),
            next => {
                let copy = &self.copies[next - 1];
                corners(copy.first + triangle - copy.start).map(|p| copy.matrix.transform_point3(p))
            }
        }
    }

    /// The light at a place of the picture where it shows `target`, or the background for
    /// `None`. `None` when it shows something else.
    fn sample(&self, place: Vec2, target: Option<Vec3>) -> Option<Vec4> {
        let (width, height) = (self.lens.size.x as i32, self.lens.size.y as i32);
        let at = place - 0.5;
        let low = at.floor();
        let part = at - low;
        let (mut sum, mut total) = (Vec4::ZERO, 0.0);
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let (x, y) = (low.x as i32 + dx, low.y as i32 + dy);
            if x < 0 || y < 0 || x >= width || y >= height {
                continue;
            }
            let along = |d: i32, part: f32| if d == 0 { 1.0 - part } else { part };
            let weight = along(dx, part.x) * along(dy, part.y);
            let index = (y * width + x) as usize;
            let hit = &self.hits[index];
            let same = match target {
                None => hit.triangle == u32::MAX,
                Some(target) if hit.triangle < Hit::LOST.triangle => {
                    // The distance to the plane of what the pixel shows, relative to the
                    // distance to the camera.
                    let [a, b, c] = self.corners(hit.triangle);
                    let normal = (b - a).cross(c - a).normalize_or_zero();
                    let away = (target - self.point(hit)).dot(normal).abs();
                    away < 0.005 * hit.distance.max(1e-3)
                }
                Some(_) => false,
            };
            if same && weight > 0.0 {
                sum += self.light[index].get() * weight;
                total += weight;
            }
        }
        (total > 0.25).then(|| sum / total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Geometry, Material, Node};

    #[test]
    fn frames_in_the_common_pool_do_not_wait_for_each_other() {
        // `strip` renders frames this way.
        let settings = PathTracing {
            denoise: false,
            ..PathTracing::samples(1)
        };
        let shot = TracedShot::new(Renderer::new(16, 16).path_traced(settings), 0..64);
        let pose = |index: usize| {
            let mut scene = Scene::new();
            let ball = Geometry::sphere(1.0, 16, 8);
            scene.add(Node::mesh(ball, Material::unlit(0xffffff)).at(
                index as f32 * 0.01,
                0.0,
                0.0,
            ));
            (scene, Camera::perspective(40.0).at(0.0, 0.0, 5.0))
        };
        let lit = (0..64usize)
            .into_par_iter()
            .filter(|&i| shot.render_linear(i, pose).rgba[8 * 16 + 8][3] > 0.9);
        assert_eq!(lit.count(), 64);
        // The frames share what does not change.
        let cache = shot.cache.lock().unwrap();
        let mut stills = cache.iter().filter_map(|(_, still)| still.get());
        let first = stills.next().unwrap();
        assert!(stills.all(|s| Arc::ptr_eq(&s.triangles, &first.triangles)));
    }

    #[test]
    fn large_frames_are_kept_for_a_shorter_time() {
        assert_eq!(kept(1 << 30), 16);
        assert!(kept(1) >= 16);
    }
    use crate::vec3;

    #[test]
    fn projection_is_the_inverse_of_the_camera_rays() {
        for camera in [
            Camera::perspective(40.0)
                .at(1.0, 2.0, 5.0)
                .look_at(vec3(0.2, 0.1, 0.0))
                .roll(0.2),
            Camera::orthographic(3.0)
                .at(1.0, 2.0, 5.0)
                .look_at(Vec3::ZERO),
        ] {
            let mut camera = camera.focus(3.0, 8.0);
            camera.shift = Vec2::new(0.1, -0.2);
            let lens = Lens::new(&camera, 200, 100);
            for pixel in [Vec2::new(0.5, 0.5), Vec2::new(120.0, 80.0)] {
                let ray = lens.center_ray(pixel);
                let point = ray.origin + ray.direction * 7.0;
                let found = lens.project(point).unwrap();
                assert!((found - pixel).length() < 0.01, "{found} {pixel}");
                // The rasterizer has to see it at the same place.
                let raster = camera.project(point, 200.0, 100.0).unwrap();
                assert!(
                    (raster.truncate() - pixel).length() < 0.01,
                    "{raster} {pixel}"
                );
                if camera.ortho_height.is_none() {
                    let found = lens.project_direction(ray.direction).unwrap();
                    assert!((found - pixel).length() < 0.01, "{found} {pixel}");
                    assert_eq!(lens.project_direction(-ray.direction), None);
                }
            }
        }
    }
}
