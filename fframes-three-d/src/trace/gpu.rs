//! The path tracer on GPUs with ray tracing hardware, through the ray queries of wgpu.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use super::{Lens, PathTracing, Traced, Tracer, bsdf, film, sky};
use crate::render::prepare::LightKind;
use crate::scene::Background;
use crate::{Blending, Camera, Scene, Shading, Side, Texture};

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
    pad: f32,
    absorption: [f32; 4],
    /// The radius of the light under the surface and its amount.
    subsurface: [f32; 4],
    /// The color of the fibers and their roughness.
    sheen: [f32; 4],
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
    pipeline: wgpu::ComputePipeline,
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

/// The light of the scene, `None` without a GPU with ray queries.
pub(crate) fn render(
    scene: &Scene,
    camera: &Camera,
    width: usize,
    height: usize,
    settings: &PathTracing,
    seed: u32,
) -> Option<Traced> {
    let device = device()?;
    // The scene is prepared outside the lock, while another frame may use the GPU.
    let tracer = Tracer::without_bvh(scene, settings);
    let data = SceneData::new(&tracer);
    let lens = Lens::new(camera, width, height);
    let device = device.lock().unwrap_or_else(PoisonError::into_inner);
    match device.trace(&tracer, &data, &lens, (width as u32, height as u32), seed) {
        Ok(mut traced) => {
            (traced.positions, traced.triangles) = tracer.into_triangles();
            Some(traced)
        }
        Err(error) => {
            eprintln!("path tracing on the GPU failed, the CPU renders: {error}");
            None
        }
    }
}

/// What the shader reads, except the acceleration structure.
struct SceneData {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    triangles: Vec<[u32; 4]>,
    materials: Vec<Material>,
    maps: Vec<Map>,
    texels: Vec<[u8; 4]>,
    emitters: Vec<Emitter>,
    lights: Vec<Light>,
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
                    pad: 0.0,
                    absorption: m.absorption().extend(0.0).to_array(),
                    subsurface: m.subsurface_radius.extend(m.subsurface).to_array(),
                    sheen: (m.sheen_color.0 * m.sheen)
                        .extend(m.sheen_roughness)
                        .to_array(),
                }
            })
            .collect();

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
            maps: images.maps,
            texels: images.texels,
            emitters,
            lights: tracer.lights.direct.iter().map(light).collect(),
            sky_texels,
            sky_size,
            blurred_offset,
            sky_cells: sky.cell_table(),
            culls,
            blends,
        }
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
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("path tracer"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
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
            pipeline,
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
        data: &SceneData,
    ) -> wgpu::Tlas {
        let fast = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
        let build = wgpu::AccelerationStructureUpdateMode::Build;
        let mut tlas = self.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None,
            max_instances: 1,
            flags: fast,
            update_mode: build,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if data.indices.is_empty() {
            encoder.build_acceleration_structures([], [&tlas]);
        } else {
            let size = wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: data.vertices.len() as u32,
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(data.indices.len() as u32),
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
            let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            tlas[0] = Some(wgpu::TlasInstance::new(&blas, identity, 0, 0xff));
            let geometry = wgpu::BlasTriangleGeometry {
                size: &size,
                vertex_buffer: vertices,
                first_vertex: 0,
                vertex_stride: size_of::<Vertex>() as u64,
                index_buffer: Some(indices),
                first_index: Some(0),
                transform_buffer: None,
                transform_buffer_offset: None,
            };
            let entry = wgpu::BlasBuildEntry {
                blas: &blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![geometry]),
            };
            encoder.build_acceleration_structures([&entry], [&tlas]);
        }
        self.queue.submit([encoder.finish()]);
        tlas
    }

    fn trace(
        &self,
        tracer: &Tracer,
        data: &SceneData,
        lens: &Lens,
        (width, height): (u32, u32),
        seed: u32,
    ) -> Result<Traced, String> {
        use wgpu::BufferUsages as Usage;
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let vertices = self.buffer(&data.vertices, Usage::BLAS_INPUT);
        let indices = self.buffer(&data.indices, Usage::BLAS_INPUT);
        let structure = self.structure(&vertices, &indices, data);
        let size = u64::from(width) * u64::from(height) * 64;
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light"),
            size,
            usage: Usage::STORAGE | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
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
        entries.push(output.as_entire_binding());
        let entries: Vec<_> = (entries.into_iter().enumerate())
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource,
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

        let samples = tracer.settings.samples.max(1);
        let (mut done, mut batch) = (0, 1);
        while done < samples {
            let count = batch.min(samples - done);
            let run = [done, count, seed, tracer.settings.bounces];
            let values = uniform_values(tracer, data, lens, [width, height], run);
            self.queue
                .write_buffer(&uniforms, 0, bytemuck::bytes_of(&values));
            let start = Instant::now();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
            }
            self.queue.submit([encoder.finish()]);
            self.wait()?;
            done += count;
            let ratio = DISPATCH.as_secs_f32() / start.elapsed().as_secs_f32().max(1e-4);
            batch = ((count as f32 * ratio.clamp(0.25, 4.0)) as u32).clamp(1, 256);
        }

        let mapped = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&output, 0, &mapped, 0, size);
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
        let pixels: &[[[f32; 4]; 4]] = bytemuck::cast_slice(&view);
        let plane = |k: usize| {
            (pixels.par_iter())
                .map(|p| Vec4::from_array(p[k]) / samples as f32)
                .collect()
        };
        let hits = (pixels.par_iter())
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
        Ok(Traced {
            light: plane(0),
            albedo: plane(1),
            normal: plane(2),
            hits,
            positions: Vec::new(),
            triangles: Vec::new(),
        })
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
    ];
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
        pad: 0,
    }
}

const _: () = assert!(
    sky::WIDTH == 512 && sky::HEIGHT == 256,
    "GRID in trace.wgsl"
);
