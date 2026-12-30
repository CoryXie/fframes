//! The path tracer on GPUs with ray tracing hardware, through the ray queries of wgpu.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use super::{Lens, PathTracing, Traced, Tracer, bsdf, caustics, film, sky};
use crate::render::prepare::LightKind;
use crate::scene::Background;
use crate::{Air, Blending, Camera, Fog, Scene, Shading, Side, Texture};

const NONE: u32 = u32::MAX;
/// Longer work on the GPU can stop the screen, or be stopped by the system.
const DISPATCH: Duration = Duration::from_millis(60);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    origin: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    shift: [f32; 2],
    size: [u32; 2],
    run: [u32; 4],
    flags: u32,
    background: u32,
    clamp: f32,
    emitters: u32,
    background_color: [f32; 3],
    lights: u32,
    ambient: [f32; 4],
    ambient_up: [f32; 4],
    sky_size: [u32; 2],
    blurred_offset: u32,
    stride: u32,
    fog_color: [f32; 3],
    fog: u32,
    fog_range: [f32; 3],
    reach: f32,
    solid: u32,
    particles: u32,
    first_sample: u32,
    noise: f32,
    air_min: [f32; 3],
    air_density: f32,
    air_max: [f32; 3],
    air_forward: f32,
    air_color: [f32; 3],
    volumes: u32,
    casters: u32,
    caster_area: f32,
    photon_radius: f32,
    round: u32,
    around: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Particle {
    position: [f32; 3],
    size: f32,
    color: [f32; 3],
    opacity: f32,
    probability: f32,
    cumulative: f32,
    additive: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    /// The position, and u in the fourth number.
    position: [f32; 4],
    /// The normal, and v in the fourth number.
    normal: [f32; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Material {
    color: [f32; 4],
    emissive: [f32; 4],
    layers: [f32; 4],
    coat_roughness: f32,
    normal_scale: f32,
    shading: u32,
    side: u32,
    maps: [u32; 4],
    bits: u32,
    transmission: f32,
    ior: f32,
    dispersion: f32,
    absorption: [f32; 4],
    /// The radius of the light under the surface and its amount.
    subsurface: [f32; 4],
    /// The color of the fibers and their roughness.
    sheen: [f32; 4],
    /// The marks of a brush and their direction, the thickness and the refractive index of a film.
    marks: [f32; 4],
    /// The first map of a number and how many there are, and the map of heights.
    first_map: u32,
    map_count: u32,
    /// The same for the maps of heights.
    first_bump: u32,
    bump_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Map {
    offset: u32,
    width: u32,
    height: u32,
    srgb: u32,
    repeat: [f32; 2],
    shift: [f32; 2],
    /// The number of a material that the texture changes, and how. For a map of heights `low` is
    /// how high it is.
    value: u32,
    channel: u32,
    low: f32,
    pad: u32,
}

/// The light of a drawing, for each material when there are any.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Toon {
    /// The color in the shade and where the edge is.
    shade: [f32; 4],
    /// The color of the picture of a ball, and how sharp the edge is.
    matcap: [f32; 4],
    rim: [f32; 4],
    /// The color of an outline and how much light changes it, -1 for other surfaces.
    ink: [f32; 4],
    /// The lift and the lighting of the rim, how even the light is, and the scale of the shift.
    more: [f32; 4],
    /// How far the textures are, their turn, and 1 when they move.
    motion: [f32; 4],
    /// The maps of the shade, the shift, the ball and the rim.
    maps: [u32; 4],
    motion_map: u32,
    pad: [u32; 3],
}

/// Smoke in a box.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Volume {
    /// The rows of the matrix from the world to cells.
    rows: [[f32; 4]; 3],
    color: [f32; 3],
    forward: f32,
    size: [u32; 3],
    density: f32,
    blocks: [u32; 3],
    looks: f32,
    first_cell: u32,
    first_block: u32,
    burns: u32,
    pad: u32,
    ramp: [[f32; 4]; crate::smoke::RAMP],
}

/// A mesh that shares its triangles with others.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Placed {
    /// The rows of the matrix to world space.
    rows: [[f32; 4]; 3],
    /// The rows of the matrix for normals.
    normals: [[f32; 4]; 3],
    color: [f32; 4],
    /// Its first triangle, and the number of that when all copies are counted.
    first: u32,
    start: u32,
    draw: u32,
    /// -1 for a copy that is mirrored.
    side: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Emitter {
    triangle: u32,
    area: f32,
    probability: f32,
    cumulative: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Light {
    color: [f32; 3],
    kind: u32,
    position: [f32; 4],
    direction: [f32; 4],
    size: [f32; 4],
}

struct Device {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Without and with fog, particles and shadow catchers.
    pipelines: [wgpu::ComputePipeline; 2],
    /// Sends photons out.
    shine: wgpu::ComputePipeline,
    /// Looks for the blocks of the picture that are clean.
    judge: wgpu::ComputePipeline,
    albedos: wgpu::Buffer,
}

/// The device with ray queries, `None` when there is none. It is made on first use. The lock
/// keeps the frames of several threads from sharing the memory of the GPU at the same time.
fn device() -> Option<&'static Mutex<Device>> {
    static DEVICE: OnceLock<Option<Mutex<Device>>> = OnceLock::new();
    DEVICE
        .get_or_init(|| match pollster::block_on(Device::new()) {
            Ok(device) => Some(Mutex::new(device)),
            Err(error) => {
                eprintln!("path tracing runs on the CPU, no GPU with ray tracing: {error}");
                None
            }
        })
        .as_ref()
}

/// Whether [`render`] works on this computer.
pub(crate) fn is_available() -> bool {
    device().is_some()
}

/// The mean light of the moments, `None` without a GPU with ray queries. The moments add up on
/// the GPU, because reading a picture back takes longer than a few samples.
pub(crate) fn render(
    moments: &[(&Scene, &Camera)],
    (width, height): (usize, usize),
    settings: &PathTracing,
    stopped: &(dyn Fn() -> bool + Sync),
) -> Option<Traced> {
    let device = device()?;
    let size = (width as u32, height as u32);
    let lock = || device.lock().unwrap_or_else(PoisonError::into_inner);
    let trace = || {
        let mut picture = None;
        let mut surfaces = (Vec::new(), Vec::new(), Vec::new());
        let prepared = super::turns::prepared(moments);
        for (first, group) in moments.chunks(prepared).enumerate() {
            // The scenes are prepared outside the lock, while another frame may use the GPU.
            let prepare = |&(scene, camera)| {
                let mut tracer = Tracer::without_bvh(scene, camera, settings, true);
                let lens = Lens::new(camera, width, height);
                tracer.find_casters(&lens);
                let data = SceneData::new(&tracer);
                (tracer, data, lens)
            };
            let ready: Vec<_> = super::turns::on_all(|| group.par_iter().map(prepare).collect());
            let device = lock();
            let picture = picture.get_or_insert_with(|| {
                let catches = |scene: &&Scene| {
                    let shading = |(_, n): (_, &crate::Node)| match &n.object {
                        crate::Object::Mesh(mesh) => {
                            mesh.material.shading == Shading::ShadowCatcher
                        }
                        _ => false,
                    };
                    scene.nodes().any(shading)
                };
                device.picture(size, moments.iter().any(|(scene, _)| catches(scene)))
            });
            for (i, (tracer, data, lens)) in ready.into_iter().enumerate() {
                let i = first * prepared + i;
                let range = super::share(settings, moments.len(), i);
                let middle = i == moments.len() / 2;
                // The middle one is needed also for a picture that nobody will see.
                if middle || !stopped() {
                    let limit = super::noise_limit(settings, moments.len(), data.catches());
                    device.trace(
                        &tracer,
                        &data,
                        &lens,
                        picture,
                        (range, limit),
                        middle,
                        stopped,
                    )?;
                }
                if middle {
                    surfaces = tracer.into_triangles();
                }
            }
        }
        let mut traced = match &picture {
            Some(picture) => lock().read(picture)?,
            None => Traced::default(),
        };
        (traced.positions, traced.triangles, traced.copies) = surfaces;
        Ok(traced)
    };
    trace()
        .map_err(|error: String| {
            eprintln!("path tracing on the GPU failed, the CPU renders: {error}");
        })
        .ok()
}

/// The sums of the samples on the GPU.
struct Picture {
    buffer: wgpu::Buffer,
    size: (u32, u32),
    /// The number of vectors for each pixel.
    stride: usize,
}

/// What the shader reads, except the acceleration structure.
struct SceneData {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    triangles: Vec<[u32; 4]>,
    materials: Vec<Material>,
    toons: Vec<Toon>,
    maps: Vec<Map>,
    texels: Vec<[u8; 4]>,
    emitters: Vec<Emitter>,
    lights: Vec<Light>,
    particles: Vec<Particle>,
    casters: Vec<Emitter>,
    /// The triangles that find the particles.
    shells: Vec<[f32; 3]>,
    /// The number of triangles before those of the shadow catchers.
    solid: usize,
    /// The number of triangles in world space.
    flat: usize,
    copies: Vec<Placed>,
    /// The first triangle and the number of them for each mesh that copies share.
    blocks: Vec<(u32, u32)>,
    /// The mesh of each copy in `blocks`.
    block_of: Vec<u32>,
    volumes: Vec<Volume>,
    /// The density and the heat of all cells, 16 bits each.
    cells: Vec<u32>,
    /// The largest density and heat of all blocks of cells.
    cell_blocks: Vec<Vec2>,
    sky_texels: Vec<[f32; 4]>,
    sky_size: [u32; 2],
    blurred_offset: u32,
    sky_cells: Vec<Vec2>,
    /// A camera ray can pass a culled side.
    culls: bool,
    /// A shadow ray can pass a surface.
    blends: bool,
}

impl SceneData {
    /// Whether there are shadow catchers.
    fn catches(&self) -> bool {
        self.solid < self.flat
    }

    fn new(tracer: &Tracer) -> Self {
        let world = &tracer.world;
        let s = &world.streams;
        let mut images = Images::default();
        let mut culls = false;
        let mut blends = false;
        let materials = world
            .draws
            .iter()
            .map(|draw| {
                let m = draw.material;
                let mut index = |map: &Option<Arc<Texture>>| {
                    map.as_ref()
                        .filter(|_| draw.has_uv)
                        .map_or(NONE, |map| images.add(map))
                };
                let maps = [
                    index(&m.map),
                    index(&m.emissive_map),
                    index(&m.metal_rough_map),
                    index(&m.normal_map),
                ];
                let first_map = images.maps.len() as u32;
                for map in m.value_maps.iter().filter(|_| draw.has_uv) {
                    let at = images.add(&map.texture) as usize;
                    let entry = &mut images.maps[at];
                    entry.value = map.value as u32;
                    entry.channel = map.channel as u32;
                    entry.low = map.low;
                }
                let map_count = images.maps.len() as u32 - first_map;
                let first_bump = images.maps.len() as u32;
                for (map, height) in draw.bumps() {
                    let at = images.add(map) as usize;
                    images.maps[at].low = height;
                }
                let bump_count = images.maps.len() as u32 - first_bump;
                culls |= m.side != Side::Double;
                let pane = m.thin && m.transmission > 0.0;
                blends |= m.is_blended() || !draw.cast_shadow || pane;
                let bits = [
                    m.is_blended(),
                    m.blending == Blending::Additive,
                    m.flat_shading,
                    draw.has_uv,
                    draw.has_color,
                    draw.cast_shadow,
                    draw.receive_shadow,
                    pane,
                    m.fog,
                    caustics::casts(m),
                    m.hair,
                    m.drawn().is_some(),
                    m.drawn().is_some_and(|toon| toon.ink.is_some()),
                ];
                let bits = (bits.iter().enumerate()).map(|(i, on)| u32::from(*on) << i);
                Material {
                    color: m.color.0.extend(m.opacity).to_array(),
                    emissive: (m.emissive.0 * m.emissive_intensity)
                        .extend(m.env_intensity)
                        .to_array(),
                    layers: [m.metalness, m.roughness, m.specular, m.clearcoat],
                    coat_roughness: m.clearcoat_roughness,
                    normal_scale: m.normal_scale,
                    shading: match m.shading {
                        Shading::Standard | Shading::ShadowCatcher => 0,
                        Shading::Unlit => 1,
                        Shading::Normals => 2,
                    },
                    side: match m.side {
                        Side::Front => 0,
                        Side::Back => 1,
                        Side::Double => 2,
                    },
                    maps,
                    bits: bits.sum(),
                    transmission: m.transmission,
                    ior: m.ior,
                    dispersion: m.dispersion,
                    absorption: m.absorption().extend(0.0).to_array(),
                    subsurface: m.subsurface_radius.extend(m.subsurface).to_array(),
                    sheen: (m.sheen_color.0 * m.sheen)
                        .extend(m.sheen_roughness)
                        .to_array(),
                    marks: [
                        m.anisotropy,
                        m.anisotropy_rotation,
                        m.film_thickness.max(0.0),
                        m.film_ior,
                    ],
                    first_map,
                    map_count,
                    first_bump,
                    bump_count,
                }
            })
            .collect();

        let toons = if world.draws.iter().any(|d| d.material.drawn().is_some()) {
            (world.draws.iter())
                .map(|draw| toon(draw, &mut images))
                .collect()
        } else {
            Vec::new()
        };

        let mut cumulative = 0f64;
        let emitters = (tracer.emitters.iter().enumerate())
            .map(|(i, e)| {
                let probability = tracer.emitter_choice.probability(i);
                cumulative += f64::from(probability);
                Emitter {
                    triangle: e.triangle,
                    area: e.area,
                    probability,
                    cumulative: cumulative as f32,
                }
            })
            .collect();

        let haze = &tracer.haze;
        let particles = (haze.items.iter())
            .zip(haze.choice.table(haze.items.len()))
            .map(|(p, chance)| Particle {
                position: p.position.to_array(),
                size: p.size,
                color: p.color.to_array(),
                opacity: p.opacity,
                probability: chance.x,
                cumulative: chance.y,
                additive: u32::from(p.additive),
                pad: 0,
            })
            .collect();

        let casters = tracer.casters.as_ref().map_or(Vec::new(), |casters| {
            (casters.triangles.iter())
                .zip(casters.choice.table(casters.triangles.len()))
                .map(|(&triangle, chance)| Emitter {
                    triangle,
                    area: 0.0,
                    probability: chance.x,
                    cumulative: chance.y,
                })
                .collect()
        });

        let mut blocks = Vec::new();
        let mut known = HashMap::new();
        let (mut copies, mut block_of) = (Vec::new(), Vec::new());
        for (copy, placed) in world.copies.iter().zip(tracer.placed()) {
            let block = *known.entry(copy.first).or_insert_with(|| {
                blocks.push((placed.first, copy.count));
                blocks.len() as u32 - 1
            });
            block_of.push(block);
            let row = |m: Mat4| [0, 1, 2].map(|i| m.row(i).to_array());
            let turned = Mat3::from_mat4(copy.matrix).inverse().transpose();
            copies.push(Placed {
                rows: row(copy.matrix),
                normals: row(Mat4::from_mat3(turned)),
                color: copy.color.to_array(),
                first: placed.first,
                start: placed.start,
                draw: copy.draw,
                side: copy.matrix.determinant().signum(),
            });
        }

        let (mut cells, mut cell_blocks) = (Vec::new(), Vec::new());
        let volumes = (tracer.volumes.iter())
            .map(|v| {
                let (first_cell, first_block) = (cells.len() as u32, cell_blocks.len() as u32);
                let pack = |c: &[half::f16; 2]| {
                    u32::from(c[0].to_bits()) | u32::from(c[1].to_bits()) << 16
                };
                cells.par_extend(v.grid.cells.par_iter().map(pack));
                cell_blocks.extend_from_slice(&v.grid.most);
                Volume {
                    rows: [0, 1, 2].map(|i| v.to_cells.row(i).to_array()),
                    color: v.smoke.color.0.to_array(),
                    forward: v.smoke.forward.clamp(-0.99, 0.99),
                    size: v.grid.size.map(|n| n as u32),
                    density: v.smoke.density,
                    blocks: v.grid.blocks.map(|n| n as u32),
                    looks: v.looks,
                    first_cell,
                    first_block,
                    burns: u32::from(v.burns()),
                    pad: 0,
                    ramp: v.ramp().map(|c| c.extend(0.0).to_array()),
                }
            })
            .collect();

        let sky = &tracer.sky;
        let (sky_size, mut sky_texels) = sky.panorama().map_or(([0; 2], Vec::new()), |p| {
            let texels = p.2.iter().map(|c| c.extend(0.0).to_array()).collect();
            ([p.0 as u32, p.1 as u32], texels)
        });
        let blurred_offset = sky_texels.len() as u32;
        if let Background::Environment { blur } = tracer.background
            && *blur > 0.0
            && !sky_texels.is_empty()
        {
            // The blurred background in the frame of the panorama, before it is turned.
            let (w, h) = (sky_size[0] as usize, sky_size[1] as usize);
            sky_texels.extend((0..w * h).map(|i| {
                let uv = Vec2::new(
                    ((i % w) as f32 + 0.5) / w as f32,
                    ((i / w) as f32 + 0.5) / h as f32,
                );
                sky.panorama_blurred(crate::EnvironmentMap::dir(uv), *blur)
                    .extend(0.0)
                    .to_array()
            }));
        }

        Self {
            vertices: (0..s.pos.len())
                .map(|i| Vertex {
                    position: s.pos[i].extend(s.uv[i].x).to_array(),
                    normal: s.nrm[i].extend(s.uv[i].y).to_array(),
                    color: s.col[i].to_array(),
                })
                .collect(),
            indices: world.tris.iter().flat_map(|t| t.v).collect(),
            triangles: (world.tris.iter())
                .map(|t| [t.v[0], t.v[1], t.v[2], t.draw])
                .collect(),
            materials,
            toons,
            maps: images.maps,
            texels: images.texels,
            emitters,
            lights: tracer.lights.direct.iter().map(light).collect(),
            particles,
            casters,
            shells: (tracer.haze.triangles().iter().flatten())
                .map(Vec3::to_array)
                .collect(),
            solid: tracer.solid,
            flat: tracer.flat,
            copies,
            blocks,
            block_of,
            volumes,
            cells,
            cell_blocks,
            sky_texels,
            sky_size,
            blurred_offset,
            sky_cells: sky.cell_table(),
            culls,
            blends,
        }
    }
}

fn toon(draw: &crate::render::prepare::Draw, images: &mut Images) -> Toon {
    let Some(toon) = draw.material.drawn() else {
        return Toon::zeroed();
    };
    let mut index = |map: &Option<Arc<Texture>>| {
        let map = map.as_ref().filter(|_| draw.has_uv);
        map.map_or(NONE, |map| images.add(map))
    };
    let maps = [&toon.shade_map, &toon.shift_map, &None, &toon.rim_map].map(&mut index);
    let motion_map = index(&toon.motion_map);
    // This one needs no texture coordinates.
    let ball = toon.matcap.as_ref().map_or(NONE, |map| images.add(map));
    let (ink, lighting) = toon.ink.unwrap_or((crate::Rgb::BLACK, -1.0));
    let scroll = toon.scroll * toon.time;
    Toon {
        shade: toon.shade.0.extend(toon.shift).to_array(),
        matcap: toon.matcap_color.0.extend(toon.hardness).to_array(),
        rim: toon.rim.0.extend(toon.rim_power).to_array(),
        ink: ink.0.extend(lighting).to_array(),
        more: [
            toon.rim_lift,
            toon.rim_lighting.clamp(0.0, 1.0),
            toon.evenness.clamp(0.0, 1.0),
            toon.shift_scale,
        ],
        motion: [
            scroll.x,
            scroll.y,
            toon.spin * toon.time,
            f32::from(toon.moves()),
        ],
        maps: [maps[0], maps[1], ball, maps[3]],
        motion_map,
        pad: [0; 3],
    }
}

fn light(light: &crate::render::prepare::LightInfo) -> Light {
    let color = light.color.to_array();
    let at = |v: &Vec3, w: f32| v.extend(w).to_array();
    match &light.kind {
        LightKind::Directional {
            direction, angle, ..
        } => Light {
            color,
            kind: 0,
            position: [0.0; 4],
            direction: at(direction, 0.0),
            size: [super::lamp::sun_height(*angle), 0.0, 0.0, 0.0],
        },
        LightKind::Point {
            position,
            distance,
            decay,
            radius,
        } => Light {
            color,
            kind: 1,
            position: at(position, *distance),
            direction: [0.0, 0.0, 0.0, *decay],
            size: [*radius, 0.0, 0.0, 0.0],
        },
        LightKind::Spot {
            position,
            direction,
            distance,
            decay,
            cos_outer,
            cos_inner,
            radius,
        } => Light {
            color,
            kind: 2,
            position: at(position, *distance),
            direction: at(direction, *decay),
            size: [*radius, *cos_outer, *cos_inner, 0.0],
        },
    }
}

/// The images of all textures one after the other. A buffer has no limit on their number and
/// their sizes, as texture bindings have.
#[derive(Default)]
struct Images {
    maps: Vec<Map>,
    texels: Vec<[u8; 4]>,
    /// Where the texels of an image start.
    offsets: HashMap<usize, u32>,
}

impl Images {
    fn add(&mut self, texture: &Texture) -> u32 {
        let key = Arc::as_ptr(texture.shared_levels()) as usize;
        let offset = *self.offsets.entry(key).or_insert_with(|| {
            let offset = self.texels.len() as u32;
            if let Some((_, _, texels)) = texture.levels().next() {
                self.texels.extend_from_slice(texels);
            }
            offset
        });
        self.maps.push(Map {
            offset,
            width: texture.width,
            height: texture.height,
            srgb: u32::from(texture.srgb),
            repeat: texture.repeat.to_array(),
            shift: texture.offset.to_array(),
            value: 0,
            channel: 0,
            low: 0.0,
            pad: 0,
        });
        self.maps.len() as u32 - 1
    }
}

impl Device {
    async fn new() -> Result<Self, String> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::PRIMARY;
        let adapter = wgpu::Instance::new(descriptor)
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| e.to_string())?;
        if !(adapter.features()).contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            return Err(format!("{} has no ray queries", adapter.get_info().name));
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("fframes_three_d path tracer"),
                required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
                required_limits: adapter.limits(),
                // SAFETY: ray queries may have bugs that lead to undefined behavior. The
                // shader uses them only in the plain way of the examples of wgpu: opaque
                // triangles, and each query is initialized and finished before it is read.
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                ..Default::default()
            })
            .await
            .map_err(|e| e.to_string())?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::include_wgsl!("trace.wgsl"));
        // Both take the same buffers, also those that one of them does not read.
        let entries: Vec<_> = (0..24)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: match binding {
                    0 => wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                    _ => wgpu::BindingType::Buffer {
                        ty: match binding {
                            1 => wgpu::BufferBindingType::Uniform,
                            _ => wgpu::BufferBindingType::Storage {
                                read_only: !matches!(binding, 13 | 16..=18),
                            },
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                },
                count: None,
            })
            .collect();
        let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str, effects: f64| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("path tracer"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("EFFECTS", effects)],
                    ..Default::default()
                },
                cache: None,
            })
        };
        let pipelines = [0.0, 1.0].map(|effects| pipeline("main", effects));
        let shine = pipeline("shine", 1.0);
        let judge = pipeline("judge", 0.0);
        if let Some(error) = scope.pop().await {
            return Err(error.to_string());
        }
        let albedos = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("albedos"),
            contents: bytemuck::cast_slice(
                &(bsdf::albedos().iter().flat_map(Vec2::to_array))
                    .chain(bsdf::glass_albedos().iter().copied())
                    .collect::<Vec<f32>>(),
            ),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Ok(Self {
            device,
            queue,
            pipelines,
            shine,
            judge,
            albedos,
        })
    }

    /// A buffer with `data`, or with one empty element, because a binding cannot be empty.
    fn buffer<T: Pod>(&self, data: &[T], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let empty = [T::zeroed()];
        let data = if data.is_empty() { &empty[..] } else { data };
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage: usage | wgpu::BufferUsages::STORAGE,
            })
    }

    fn wait(&self) -> Result<(), String> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    /// The acceleration structure of the triangles.
    fn structure(
        &self,
        vertices: &wgpu::Buffer,
        indices: &wgpu::Buffer,
        shells: &wgpu::Buffer,
        data: &SceneData,
    ) -> wgpu::Tlas {
        let fast = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
        let build = wgpu::AccelerationStructureUpdateMode::Build;
        let mut tlas = self.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None,
            max_instances: 3 + data.copies.len() as u32,
            flags: fast,
            update_mode: build,
        });
        // Each kind has a bit of its own, so that a ray can look for one of them.
        let solid = data.solid as u32 * 3;
        let surfaces = |range: Range<u32>| (vertices, data.vertices.len(), Some(indices), range);
        let parts = [
            surfaces(0..solid),
            (shells, data.shells.len(), None, 0..data.shells.len() as u32),
            surfaces(solid..data.flat as u32 * 3),
        ];
        let blocks =
            (data.blocks.iter()).map(|(first, count)| surfaces(first * 3..(first + count) * 3));
        let parts: Vec<_> = (parts.into_iter().chain(blocks).enumerate())
            .filter(|(_, (.., range))| !range.is_empty())
            .map(|(i, (vertices, count, indices, range))| {
                let size = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: count as u32,
                    index_format: indices.map(|_| wgpu::IndexFormat::Uint32),
                    index_count: indices.map(|_| range.len() as u32),
                    flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                };
                let blas = self.device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: None,
                        flags: fast,
                        update_mode: build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles {
                        descriptors: vec![size.clone()],
                    },
                );
                if i < 3 {
                    let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                    tlas[i] = Some(wgpu::TlasInstance::new(&blas, identity, 0, 1 << i));
                }
                // The number of a copy starts at 1, and 0 is what is in world space.
                for (k, copy) in data.copies.iter().enumerate() {
                    if data.block_of[k] as usize + 3 == i {
                        let place = std::array::from_fn(|n| copy.rows[n / 4][n % 4]);
                        let copy = wgpu::TlasInstance::new(&blas, place, k as u32 + 1, 1);
                        tlas[3 + k] = Some(copy);
                    }
                }
                (blas, size, vertices, indices, range.start)
            })
            .collect();
        let entries: Vec<_> = (parts.iter())
            .map(|(blas, size, vertices, indices, first)| {
                let stride = if indices.is_some() {
                    size_of::<Vertex>()
                } else {
                    size_of::<[f32; 3]>()
                };
                let geometry = wgpu::BlasTriangleGeometry {
                    size,
                    vertex_buffer: vertices,
                    first_vertex: 0,
                    vertex_stride: stride as u64,
                    index_buffer: *indices,
                    first_index: indices.map(|_| *first),
                    transform_buffer: None,
                    transform_buffer_offset: None,
                };
                wgpu::BlasBuildEntry {
                    blas,
                    geometry: wgpu::BlasGeometries::TriangleGeometries(vec![geometry]),
                }
            })
            .collect();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.build_acceleration_structures(&entries, [&tlas]);
        self.queue.submit([encoder.finish()]);
        tlas
    }

    /// An empty picture. `catches` makes room for shadows on shadow catchers.
    fn picture(&self, size: (u32, u32), catches: bool) -> Picture {
        let stride = if catches { 6 } else { 4 };
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light"),
            size: u64::from(size.0) * u64::from(size.1) * 16 * stride as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Picture {
            buffer,
            size,
            stride,
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// Adds the samples `range` of a moment to `picture`. The surfaces in it are those of the
    /// `middle` moment.
    fn trace(
        &self,
        tracer: &Tracer,
        data: &SceneData,
        lens: &Lens,
        picture: &Picture,
        (range, noise): (Range<u32>, f32),
        middle: bool,
        stopped: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), String> {
        use wgpu::BufferUsages as Usage;
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let vertices = self.buffer(&data.vertices, Usage::BLAS_INPUT);
        let indices = self.buffer(&data.indices, Usage::BLAS_INPUT);
        let shells = self.buffer(&data.shells, Usage::BLAS_INPUT);
        let structure = self.structure(&vertices, &indices, &shells, data);
        let catches = data.catches();
        let (width, height) = picture.size;
        let uniforms = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: size_of::<Uniforms>() as u64,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let none = Usage::empty();
        let buffers = [
            self.buffer(&data.triangles, none),
            self.buffer(&tracer.emitter_of, none),
            self.buffer(&data.materials, none),
            self.buffer(&data.maps, none),
            self.buffer(&data.texels, none),
            self.buffer(&data.emitters, none),
            self.buffer(&data.lights, none),
            self.buffer(&data.sky_texels, none),
            self.buffer(
                &data
                    .sky_cells
                    .iter()
                    .map(Vec2::to_array)
                    .collect::<Vec<_>>(),
                none,
            ),
        ];
        let mut entries = vec![
            structure.as_binding(),
            uniforms.as_entire_binding(),
            vertices.as_entire_binding(),
        ];
        entries.extend(buffers.iter().map(wgpu::Buffer::as_entire_binding));
        entries.push(self.albedos.as_entire_binding());
        entries.push(picture.buffer.as_entire_binding());
        let particles = self.buffer(&data.particles, none);
        entries.push(particles.as_entire_binding());
        let casters = self.buffer(&data.casters, none);
        entries.push(casters.as_entire_binding());
        let count = if data.casters.is_empty() {
            1
        } else {
            u64::from(caustics::PHOTONS)
        };
        let room = |size: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("photons"),
                size,
                usage: Usage::STORAGE | Usage::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let blocks = room(u64::from(width.div_ceil(8) * height.div_ceil(8)) * 4);
        let (photons, lists) = (room(count * 64), room(u64::from(caustics::LISTS) * 4));
        entries.push(photons.as_entire_binding());
        entries.push(lists.as_entire_binding());
        entries.push(blocks.as_entire_binding());
        let copies = self.buffer(&data.copies, none);
        entries.push(copies.as_entire_binding());
        let blocks: Vec<[f32; 2]> = data.cell_blocks.iter().map(Vec2::to_array).collect();
        let smoke = [
            self.buffer(&data.volumes, none),
            self.buffer(&data.cells, none),
            self.buffer(&blocks, none),
        ];
        entries.extend(smoke.iter().map(wgpu::Buffer::as_entire_binding));
        let toons = self.buffer(&data.toons, none);
        entries.push(toons.as_entire_binding());
        let entries: Vec<_> = (entries.into_iter().enumerate())
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource,
            })
            .collect();
        let special = |m: &crate::Material| {
            m.hair
                || m.toon.is_some()
                || m.anisotropy > 0.0
                || m.film_thickness > 0.0
                || m.dispersion > 0.0
                || m.bump_map.is_some()
                || !m.wrinkles.is_empty()
                || !m.value_maps.is_empty()
        };
        let effects = (tracer.world.draws.iter()).any(|d| special(d.material))
            || !data.volumes.is_empty()
            || !data.copies.is_empty()
            || !data.casters.is_empty()
            || tracer.fog.is_some()
            || tracer.air.is_some()
            || !data.particles.is_empty()
            || catches;
        let pipeline = &self.pipelines[usize::from(effects)];
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

        let (mut done, mut batch) = (range.start, 1);
        while done < range.end && !(done > range.start && stopped()) {
            let mut count = batch.min(range.end - done);
            // New photons come after a fixed number of samples, so that every computer makes the
            // same picture.
            let since = (done - range.start) % caustics::REFRESH;
            let shines = !data.casters.is_empty();
            if shines || noise > 0.0 {
                count = count.min(caustics::REFRESH - since);
            }
            let judges = noise > 0.0 && since == 0 && done >= range.start + super::LEAST;
            let run = [done, count, tracer.settings.seed, tracer.settings.bounces];
            let mut values = uniform_values(tracer, data, lens, [width, height], run);
            values.first_sample = if middle { range.start } else { NONE };
            values.stride = picture.stride as u32;
            values.noise = noise;
            values.round = done - since;
            self.queue
                .write_buffer(&uniforms, 0, bytemuck::bytes_of(&values));
            let start = Instant::now();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            if shines && since == 0 {
                encoder.clear_buffer(&lists, 0, None);
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.shine);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(caustics::PHOTONS / 64, 1, 1);
            }
            if judges {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.judge);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(width.div_ceil(64), height.div_ceil(64), 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
            }
            self.queue.submit([encoder.finish()]);
            self.wait()?;
            done += count;
            let ratio = DISPATCH.as_secs_f32() / start.elapsed().as_secs_f32().max(1e-4);
            batch = ((count as f32 * ratio.clamp(0.25, 4.0)) as u32).clamp(1, 256);
        }

        for scope in [memory, validation] {
            if let Some(error) = pollster::block_on(scope.pop()) {
                return Err(error.to_string());
            }
        }
        Ok(())
    }

    /// The picture as the mean of the samples of each pixel.
    fn read(&self, picture: &Picture) -> Result<Traced, String> {
        use wgpu::BufferUsages as Usage;
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let Picture { buffer, stride, .. } = picture;
        let (size, stride) = (buffer.size(), *stride);
        let mapped = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &mapped, 0, size);
        self.queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        mapped.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r.map_err(|e| e.to_string()));
        });
        self.wait()?;
        for scope in [memory, validation] {
            if let Some(error) = pollster::block_on(scope.pop()) {
                return Err(error.to_string());
            }
        }
        receiver.recv().map_err(|e| e.to_string())??;
        let view = mapped
            .slice(..)
            .get_mapped_range()
            .map_err(|e| e.to_string())?;
        let values: &[[f32; 4]] = bytemuck::cast_slice(&view);
        let decode = || {
            let pixels = values.par_chunks_exact(stride);
            let plane = |k: usize| -> Vec<Vec4> {
                (pixels.clone())
                    .map(|p| {
                        // The fourth number of the albedo is that of the samples.
                        let mean = Vec4::from_array(p[k]) / p[1][3].max(1.0);
                        if k == 1 || k == 2 {
                            mean.with_w(0.0)
                        } else {
                            mean
                        }
                    })
                    .collect()
            };
            let shadow = |k: usize| if stride > 4 { plane(k) } else { Vec::new() };
            let hits = (pixels.clone())
                .map(|p| {
                    let [triangle, x, y, distance] = p[3];
                    if distance < 0.0 {
                        return film::Hit::NONE;
                    }
                    film::Hit {
                        triangle: triangle.to_bits(),
                        weights: Vec2::new(x, y),
                        distance,
                    }
                })
                .collect();
            Traced {
                light: plane(0),
                shade: shadow(4),
                caught: shadow(5),
                albedo: plane(1),
                normal: plane(2),
                hits,
                positions: Vec::new(),
                triangles: Vec::new(),
                copies: Vec::new(),
            }
        };
        Ok(super::turns::on_all(decode))
    }
}

fn uniform_values(
    tracer: &Tracer,
    data: &SceneData,
    lens: &Lens,
    size: [u32; 2],
    run: [u32; 4],
) -> Uniforms {
    let (background, color) = match tracer.background {
        Background::Transparent => (0, Vec3::ZERO),
        Background::Color(color) => (1, color.0),
        Background::Environment { blur } if *blur > 0.0 => (3, Vec3::ZERO),
        Background::Environment { .. } => (2, Vec3::ZERO),
    };
    let flags = [
        lens.orthographic,
        tracer.sky.is_sampled(),
        data.blends,
        data.culls,
        tracer.haze.dims,
        !tracer.haze.choice.is_empty(),
        !data.toons.is_empty(),
    ];
    let (fog, near, far, density) = match tracer.fog {
        None => (0, 0.0, 0.0, 0.0),
        Some(Fog::Linear { near, far, .. }) => (1, near, far, 0.0),
        Some(Fog::Exp2 { density, .. }) => (2, 0.0, 0.0, density),
    };
    let air = (tracer.air).unwrap_or(Air::new(0.0, Vec3::ZERO, Vec3::ZERO));
    let around = tracer.around;
    let (intensity, turn) = tracer.sky.placement();
    let (ambient, ambient_up) = tracer.sky.ambient;
    Uniforms {
        origin: lens.origin.extend(lens.near).to_array(),
        forward: lens.forward.extend(lens.far).to_array(),
        right: lens.right.extend(lens.aperture).to_array(),
        up: lens.up.extend(lens.focus).to_array(),
        shift: lens.shift.to_array(),
        size,
        run,
        flags: (flags.iter().enumerate())
            .map(|(i, on)| u32::from(*on) << i)
            .sum(),
        background,
        clamp: tracer.settings.clamp,
        emitters: data.emitters.len() as u32,
        background_color: color.to_array(),
        lights: data.lights.len() as u32,
        ambient: ambient.extend(turn).to_array(),
        ambient_up: ambient_up.extend(intensity).to_array(),
        sky_size: data.sky_size,
        blurred_offset: data.blurred_offset,
        stride: 4,
        fog_color: tracer.fog.map_or(Vec3::ZERO, |f| f.color().0).to_array(),
        fog,
        fog_range: [near, far, density],
        reach: tracer.haze.reach,
        solid: if data.catches() {
            data.solid as u32
        } else {
            NONE
        },
        particles: data.particles.len() as u32,
        first_sample: 0,
        noise: 0.0,
        air_min: air.bounds.min.to_array(),
        air_density: air.density,
        air_max: air.bounds.max.to_array(),
        air_forward: air.forward.clamp(-0.99, 0.99),
        air_color: air.color.0.to_array(),
        volumes: tracer.volumes.len() as u32,
        casters: data.casters.len() as u32,
        caster_area: (tracer.casters.as_ref()).map_or(0.0, |c| {
            c.choice.total * data.lights.len() as f32 / caustics::PHOTONS as f32
        }),
        photon_radius: tracer.casters.as_ref().map_or(1.0, |c| c.radius),
        round: 0,
        around: (around.absorption.extend(around.scale)).to_array(),
    }
}

const _: () = assert!(
    sky::WIDTH == 512 && sky::HEIGHT == 256,
    "GRID in trace.wgsl"
);
