// The path tracer of `mod.rs` for GPUs with ray queries. It takes the same random numbers in
// the same order, so both make the same picture except for rounding. Change them together.
enable wgpu_ray_query;

struct Uniforms {
    origin: vec3f, near: f32,
    forward: vec3f, far: f32,
    right: vec3f, aperture: f32,
    up: vec3f, focus: f32,
    shift: vec2f, size: vec2u,
    // First sample, number of samples, seed, bounces.
    run: vec4u,
    // Bits: 1 orthographic, 2 sky is sampled, 4 blended surfaces exist, 8 a surface is culled,
    // 16 particles take light away, 32 particles are sampled.
    flags: u32,
    // 0 transparent, 1 color, 2 sky, 3 blurred sky.
    background: u32,
    clamp: f32, emitters: u32,
    background_color: vec3f, lights: u32,
    // The light of the horizon, and what the direction up adds. The panorama turns by `turn`.
    ambient: vec3f, turn: f32,
    ambient_up: vec3f, sky_intensity: f32,
    sky_size: vec2u, blurred_offset: u32,
    // The number of vectors for each pixel of the output.
    stride: u32,
    // 0 none, 1 linear, 2 squared.
    fog_color: vec3f, fog: u32,
    // Near, far and density, and how far behind its middle a particle is found.
    fog_range: vec3f, reach: f32,
    // The first triangle of the shadow catchers, and the number of particles.
    solid: u32, particles: u32,
    // The first sample of the moment that gives the surfaces, and the grain at which blocks of
    // the picture stop.
    first: u32, noise: f32,
    air_min: vec3f, air_density: f32,
    air_max: vec3f, air_forward: f32,
    air_color: vec3f, volumes: u32,
    // The number of triangles that photons start at, their area for each photon and lamp, how
    // near a photon has to be, and the seed of the round.
    casters: u32, caster_area: f32, photon_radius: f32, round: u32,
    // What is around the camera: absorption, and the scale of photons.
    around: vec4f,
};

struct Vertex { position: vec3f, u: f32, normal: vec3f, v: f32, color: vec4f };

struct Material {
    color: vec4f,
    emissive: vec3f, env_intensity: f32,
    metalness: f32, roughness: f32, specular: f32, coat: f32,
    coat_roughness: f32, normal_scale: f32, shading: u32, side: u32,
    // map, emissive map, metal and roughness map, normal map
    maps: vec4u,
    bits: u32, transmission: f32, ior: f32, dispersion: f32,
    // What glass takes away per meter.
    absorption: vec4f,
    // How far each color goes under the surface, and the amount.
    radius: vec3f, subsurface: f32,
    sheen: vec3f, sheen_roughness: f32,
    // The marks of a brush and their direction, the thickness and the refractive index of a film.
    marks: vec4f,
    // The first map of a number and how many there are, and the same for maps of heights.
    first_map: u32, map_count: u32, first_bump: u32, bump_count: u32,
};
const BLENDED = 1u; const ADDITIVE = 2u; const FLAT = 4u; const HAS_UV = 8u;
const HAS_COLOR = 16u; const CASTS = 32u; const RECEIVES = 64u; const THIN = 128u; const FOG = 256u; const LENS = 512u; const HAIR = 1024u; const TOON = 2048u; const INK = 4096u;

struct Map { offset: u32, width: u32, height: u32, srgb: u32, repeat: vec2f, shift: vec2f,
    // The number of a material that the texture changes, and how.
    value: u32, channel: u32, low: f32, pad: u32 };
// Smoke in a box: the rows of the matrix from the world to cells, and the light of fire by its heat.
// `Toon` in `gpu.rs`.
struct Toon { shade: vec3f, shift: f32, matcap: vec3f, hardness: f32, rim: vec3f, rim_power: f32,
    ink: vec3f, ink_lighting: f32, rim_lift: f32, rim_lighting: f32, evenness: f32, shift_scale: f32,
    motion: vec4f, maps: vec4u, motion_map: u32, pad0: u32, pad1: u32, pad2: u32 };
struct Volume { rows: array<vec4f, 3>, color: vec3f, forward: f32, size: vec3u, density: f32,
    blocks: vec3u, looks: f32, first_cell: u32, first_block: u32, burns: u32, pad: u32,
    ramp: array<vec4f, 32> };
// A mesh that shares its triangles with others: the rows of its matrices to world space for places
// and for normals, its first triangle, the number of that when all copies are counted, its
// material, and -1 when it is mirrored.
struct Placed { rows: array<vec4f, 3>, normals: array<vec4f, 3>, color: vec4f,
    first: u32, start: u32, draw: u32, side: f32 };
struct Emitter { triangle: u32, area: f32, probability: f32, cumulative: f32 };
struct Photon {
    position: vec3f, next: u32,
    light: vec3f, pad0: f32,
    from_: vec3f, pad1: f32,
    face: vec3f, pad2: f32,
};
struct Particle {
    position: vec3f, size: f32,
    color: vec3f, opacity: f32,
    probability: f32, cumulative: f32, additive: u32, pad: u32,
};
struct Light {
    color: vec3f, kind: u32,
    position: vec3f, cutoff: f32,
    direction: vec3f, decay: f32,
    // The radius, or the height of the cone of a sun.
    size: f32, cos_outer: f32, cos_inner: f32, pad: f32,
};

@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<uniform> u: Uniforms;
@group(0) @binding(2) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(3) var<storage, read> triangles: array<vec4u>;
@group(0) @binding(4) var<storage, read> emitter_of: array<u32>;
@group(0) @binding(5) var<storage, read> materials: array<Material>;
@group(0) @binding(6) var<storage, read> maps: array<Map>;
@group(0) @binding(7) var<storage, read> texels: array<u32>;
@group(0) @binding(8) var<storage, read> emitters: array<Emitter>;
@group(0) @binding(9) var<storage, read> lights: array<Light>;
@group(0) @binding(10) var<storage, read> sky_texels: array<vec4f>;
// Probability and running sum: the rows, then the cells of each row.
@group(0) @binding(11) var<storage, read> sky_cells: array<vec2f>;
// The table of `albedo`, and after it that of `glass_albedo` in pairs.
@group(0) @binding(12) var<storage, read> albedos: array<vec2f>;
// Light and coverage, albedo, normal and the surface in the middle of each pixel. With shadow
// catchers also what a full shadow adds, and the light on them with and without shadows.
@group(0) @binding(13) var<storage, read_write> output: array<vec4f>;
@group(0) @binding(14) var<storage, read> particles: array<Particle>;
@group(0) @binding(15) var<storage, read> casters: array<Emitter>;
@group(0) @binding(16) var<storage, read_write> photons: array<Photon>;
@group(0) @binding(17) var<storage, read_write> photon_lists: array<atomic<u32>>;
// 1 for each block of 8 x 8 pixels that is clean.
@group(0) @binding(18) var<storage, read_write> clean: array<u32>;
@group(0) @binding(19) var<storage, read> copies: array<Placed>;
@group(0) @binding(20) var<storage, read> volumes: array<Volume>;
// The density and the heat of each cell, and the largest ones of each block of cells.
@group(0) @binding(21) var<storage, read> cells: array<u32>;
@group(0) @binding(22) var<storage, read> cell_blocks: array<vec2f>;

// Fog, air, particles, shadow catchers, hair, brushed metal, films, rainbows and maps of
// numbers. Without them the shader is faster.
override EFFECTS: bool = true;

const PI = 3.14159265358979;
const TAU = 6.28318530717959;
const NONE = 0xffffffffu;
// The density of a camera ray, which no other strategy can sample.
const CERTAIN = -1.0;
const GRID = vec2u(512u, 256u);
const TABLE = 32u;
const GLASS = 16u;

// ---- random numbers and mappings, `sampler.rs`

var<private> rng_pixel: u32;
var<private> rng_sample: u32;
var<private> rng_dimension: u32;

fn hash(x: u32) -> u32 {
    let s = x * 747796405u + 2891336453u;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (word >> 22u) ^ word;
}
fn scramble(a: u32, seed: u32) -> u32 {
    var x = a;
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16u) | 1u;
    x ^= x * 0x05526c56u;
    return x ^ (x * 0x53a22864u);
}
fn sobol(a: u32) -> u32 {
    var x = a;
    x ^= x >> 16u;
    x ^= (x >> 8u) & 0x00ff00ffu;
    x ^= (x >> 4u) & 0x0f0f0f0fu;
    x ^= (x >> 2u) & 0x33333333u;
    return x ^ ((x >> 1u) & 0x55555555u);
}
fn random2() -> vec2f {
    let seed = hash(rng_pixel ^ rng_dimension);
    rng_dimension++;
    let index = reverseBits(scramble(reverseBits(rng_sample), seed));
    let x = reverseBits(scramble(index, hash(seed ^ 1u)));
    let y = reverseBits(scramble(sobol(index), hash(seed ^ 2u)));
    return vec2f(f32(x >> 8u), f32(y >> 8u)) / 16777216.0;
}
fn random() -> f32 { return random2().x; }

struct Basis { t: vec3f, b: vec3f };
fn basis(n: vec3f) -> Basis {
    let s = select(1.0, -1.0, n.z < 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return Basis(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y));
}
fn cone(r: vec2f, height: f32) -> vec3f {
    let z = r.x * height;
    let s = sqrt(max(z * (2.0 - z), 0.0));
    return vec3f(s * cos(TAU * r.y), s * sin(TAU * r.y), 1.0 - z);
}
fn mis(a: f32, b: f32) -> f32 {
    if a < 0.0 { return 1.0; }
    let a2 = a * a; let b2 = b * b;
    if a2 + b2 > 0.0 { return a2 / (a2 + b2); }
    return 0.0;
}

// ---- surfaces, `bsdf.rs`

struct Bsdf { base: vec3f, metalness: f32, alpha: f32, f0: f32, coat: f32, coat_alpha: f32,
    transmission: f32, eta: f32, subsurface: f32, sheen: vec3f, sheen_roughness: f32,
    // The roughness along X and Y, and the thickness and the refractive index of a film.
    alphas: vec2f, film: vec2f };
fn exit_bsdf() -> Bsdf {
    return Bsdf(vec3f(1.0), 0.0, 1.0, 0.0, 0.0, 0.002025, 0.0, 1.5, 0.0, vec3f(0.0), 0.5, vec2f(1.0), vec2f(0.0));
}
struct Scattered { f: vec3f, density: f32 };

fn albedo(alpha: f32, c: f32) -> vec2f {
    let x = sqrt(clamp(c, 0.0, 1.0)) * f32(TABLE - 1u);
    let y = sqrt(clamp(alpha, 0.0, 1.0)) * f32(TABLE - 1u);
    let x0 = min(u32(x), TABLE - 2u); let y0 = min(u32(y), TABLE - 2u);
    let fx = x - f32(x0); let i = y0 * TABLE + x0;
    let top = mix(albedos[i], albedos[i + 1u], fx);
    let bottom = mix(albedos[i + TABLE], albedos[i + TABLE + 1u], fx);
    return mix(top, bottom, y - f32(y0));
}
fn pow5(x: f32) -> f32 { let y = x * x; return y * y * x; }
fn schlick(f0: vec3f, voh: f32) -> vec3f { return f0 + (1.0 - f0) * pow5(1.0 - voh); }

// Thin films, dispersion: `thin_film.rs`
struct Waves { even: vec3f, odd: vec3f };
fn waves(nanometers: f32) -> Waves {
    let x = nanometers * 1e-3 * TAU;
    let r = vec4f(0.04643, 0.06711, 0.08258, 0.12462) * x;
    let g = vec4f(0.17858, 0.05131, 0.10424, 0.09223) * x;
    let b = vec4f(0.05219, 0.11679, 0.03, 0.11197) * x;
    let r_bells = vec4f(0.30373, 1.29746, 0.09997, -0.70116) * exp(-0.5 * r * r);
    let g_bells = vec4f(0.16891, -0.11239, 1.08254, -0.13906) * exp(-0.5 * g * g);
    let b_bells = vec4f(-0.04787, 1.18835, 0.00813, -0.14861) * exp(-0.5 * b * b);
    let r_turn = vec4f(1.75543, 1.64142, 2.27575, 1.89716) * x;
    let g_turn = vec4f(1.96767, 1.61369, 1.84129, 2.2483) * x;
    let b_turn = vec4f(2.42875, 2.22061, 1.86948, 1.82076) * x;
    return Waves(vec3f(dot(r_bells, cos(r_turn)), dot(g_bells, cos(g_turn)), dot(b_bells, cos(b_turn))),
        vec3f(dot(r_bells, sin(r_turn)), dot(g_bells, sin(g_turn)), dot(b_bells, sin(b_turn))));
}
fn film_part(front: f32, up_x: vec3f, up_y: vec3f, down_x: vec3f, down_y: vec3f, once: Waves, twice: Waves, thrice: Waves) -> vec3f {
    let size = max(down_x * down_x + down_y * down_y, vec3f(1e-12));
    let x = (up_x * down_x + up_y * down_y) / size * -front;
    let y = (up_y * down_x - up_x * down_y) / size * -front;
    let back = (up_x * up_x + up_y * up_y) / size;
    let f = front * front;
    let lost = (1.0 - f) * (1.0 - back) / max(1.0 - f * back, vec3f(1e-6));
    let x2 = x * x - y * y; let y2 = 2.0 * x * y;
    let swing = x * once.even - y * once.odd + x2 * twice.even - y2 * twice.odd
        + (x2 * x - y2 * y) * thrice.even - (x2 * y + y2 * x) * thrice.odd;
    return 1.0 - lost * (1.0 + 2.0 * swing);
}
struct Index { n: vec3f, k: vec3f };
fn film_reflectance(c: f32, film: vec2f, base: Index) -> vec3f {
    let c0 = clamp(c, 1e-4, 1.0);
    let flat = 1.0 - c0 * c0;
    let c1 = sqrt(max(1.0 - flat / (film.y * film.y), 1e-6));
    let square_x = base.n * base.n - base.k * base.k; let square_y = 2.0 * base.n * base.k;
    let a = square_x - flat;
    let size = sqrt(a * a + square_y * square_y);
    let x = sqrt(max((size + a) * 0.5, vec3f(0.0))); let y = sqrt(max((size - a) * 0.5, vec3f(0.0)));
    let way = 2.0 * film.y * film.x * c1;
    let once = waves(way); let twice = waves(2.0 * way); let thrice = waves(3.0 * way);
    let front = film.y * c1;
    let across = film_part((c0 - front) / (c0 + front), front - x, -y, front + x, y, once, twice, thrice);
    let along = film_part((film.y * c0 - c1) / (film.y * c0 + c1),
        square_x * c1 - film.y * x, square_y * c1 - film.y * y,
        square_x * c1 + film.y * x, square_y * c1 + film.y * y, once, twice, thrice);
    return clamp((across + along) * 0.5, vec3f(0.0), vec3f(1.0));
}
fn clear_index(ior: f32) -> Index { return Index(vec3f(ior), vec3f(0.0)); }
fn metal_index(f0: vec3f) -> Index {
    let r = clamp(f0, vec3f(0.0), vec3f(0.999));
    let root = sqrt(r);
    let edge = r + (1.0 - r) * 0.46266436;
    let most = (1.0 + root) / (1.0 - root);
    let n = most + ((1.0 - r) / (1.0 + r) - most) * edge;
    let k = (r * (n + 1.0) * (n + 1.0) - (n - 1.0) * (n - 1.0)) / (1.0 - r);
    return Index(n, sqrt(max(k, vec3f(0.0))));
}
fn bell(w: f32, weight: f32, place: f32, left: f32, right: f32) -> f32 {
    let q = (w - place) / select(right, left, w < place);
    return weight * exp(-0.5 * q * q);
}
fn color_of(w: f32) -> vec3f {
    let x = bell(w, 1.056, 599.8, 37.9, 31.0) + bell(w, 0.362, 442.0, 16.0, 26.7) - bell(w, 0.065, 501.1, 20.4, 26.2);
    let y = bell(w, 0.821, 568.8, 46.9, 40.5) + bell(w, 0.286, 530.9, 16.3, 31.1);
    let z = bell(w, 1.217, 437.0, 11.8, 36.0) + bell(w, 0.681, 459.0, 26.0, 13.8);
    return vec3f(1.4913 * x - 0.7074 * y - 0.2294 * z, -0.4722 * x + 0.914 * y + 0.02025 * z,
        0.02578 * x - 0.09453 * y + 0.4898 * z) * (pow5(560.0 / w) / (exp(2212.18 / w) - 1.0));
}
// The wavelength in nanometers after the path met glass that splits light, 0 before.
var<private> wave: f32;
fn split(m: Material) -> vec3f {
    if !EFFECTS || m.dispersion <= 0.0 || m.transmission <= 0.0 || (m.bits & THIN) != 0u || wave != 0.0 { return vec3f(1.0); }
    wave = 538.0 - 138.88889 * atanh(0.8569106 - 1.827502 * random());
    let c = cosh(0.0072 * (wave - 538.0));
    return color_of(wave) * (c * c / 0.0039398042);
}

/// `D · G2 / (4 · cos · cos)`, and the density of `visible_normal`.
fn ggx(wo: vec3f, wi: vec3f, h: vec3f, alpha: vec2f) -> vec2f {
    let q = vec3f(h.xy / alpha, h.z);
    let d = dot(q, q);
    let distribution = 1.0 / (PI * alpha.x * alpha.y * d * d);
    let root_o = length(vec3f(wo.xy * alpha, wo.z));
    let root_i = length(vec3f(wi.xy * alpha, wi.z));
    let visibility = 0.5 / max(wi.z * root_o + wo.z * root_i, 1e-12);
    return vec2f(distribution * visibility, distribution / (2.0 * (wo.z + root_o)));
}
fn visible_normal(wo: vec3f, alpha: vec2f, r: vec2f) -> vec3f {
    let w = normalize(vec3f(wo.xy * alpha, wo.z));
    let z = (1.0 - r.y) * (1.0 + w.z) - w.z;
    let s = sqrt(max(1.0 - z * z, 0.0));
    let h = vec3f(s * cos(TAU * r.x), s * sin(TAU * r.x), z) + w;
    return normalize(vec3f(h.xy * alpha, max(h.z, 1e-7)));
}
/// The even roughness that keeps as much light as the two of brushed metal.
fn wide_alpha(b: Bsdf) -> f32 {
    if !EFFECTS || b.alphas.x == b.alphas.y { return b.alpha; }
    return sqrt(dot(b.alphas, b.alphas) * 0.5);
}
fn largest(v: vec3f) -> f32 { return max(v.x, max(v.y, v.z)); }
fn has_film(b: Bsdf) -> bool { return EFFECTS && b.film.x > 0.0; }
fn metal_fresnel(b: Bsdf, voh: f32) -> vec3f {
    if has_film(b) { return film_reflectance(voh, b.film, metal_index(b.base)); }
    return schlick(b.base, voh);
}
fn dielectric_fresnel(b: Bsdf, voh: f32) -> vec3f {
    if has_film(b) && b.f0 > 0.0 {
        let root = sqrt(clamp(b.f0, 0.0, 0.999));
        return film_reflectance(voh, b.film, clear_index((1.0 + root) / (1.0 - root)));
    }
    return vec3f(b.f0 + (min(b.f0 * 25.0, 1.0) - b.f0) * pow5(1.0 - voh));
}
/// The part of the light that glass reflects for each color, and as a chance.
fn glass_fresnel(b: Bsdf, voh: f32) -> vec4f {
    let plain = fresnel(voh, b.eta);
    if !has_film(b) || plain >= 1.0 { return vec4f(plain); }
    var c = voh; var ior = b.eta;
    if b.eta < 1.0 {
        c = sqrt(max(1.0 - (1.0 - voh * voh) / (b.eta * b.eta), 0.0));
        ior = 1.0 / b.eta;
    }
    let color = film_reflectance(c, b.film, clear_index(ior));
    return vec4f(color, (color.x + color.y + color.z) / 3.0);
}
fn dielectric_albedo(b: Bsdf, a: vec2f, c: f32) -> f32 {
    if has_film(b) { return largest(dielectric_fresnel(b, c)); }
    let single = b.f0 * a.x + min(b.f0 * 25.0, 1.0) * a.y;
    return single * (1.0 + b.f0 * (1.0 / (a.x + a.y) - 1.0));
}
fn coat_albedo(b: Bsdf, c: f32) -> f32 {
    let a = albedo(b.coat_alpha, c);
    return (0.04 * a.x + a.y) * b.coat;
}
fn share(x: f32, sum: f32, on: bool) -> f32 { return select(0.0, 0.05 + 0.85 * x / sum, on); }
struct Fibers { albedo: f32, a: f32, b: f32 };
fn fibers(c: f32, roughness: f32) -> Fibers {
    let x = clamp(c, 0.0, 1.0); let y = clamp(roughness, 0.01, 1.0);
    let s = y * (0.0206607 + 1.58491 * y) / (0.0379424 + y * (1.32227 + y));
    let m = y * (-0.193854 + y * (-1.14885 + y * (1.7932 - 0.95943 * y * y))) / (0.046391 + y);
    let o = y * (0.000654023 + (-0.0207818 + 0.119681 * y) * y) / (1.26264 + y * (-1.92021 + y));
    let q = (x - m) / s;
    let bell = exp(-0.5 * q * q) / (s * sqrt(TAU));
    return Fibers(clamp(bell + o, 0.0, 1.0),
        (2.58126 * x + 0.813703 * y) * y / (1.0 + 0.310327 * x * x + 2.60994 * x * y),
        sqrt(1.0 - x) * (y - 1.0) * y * y * y
            / (0.0000254053 + 1.71228 * x - 1.71506 * x * y + 1.34174 * y * y));
}
fn fiber_axis(wo: vec3f) -> vec2f {
    let l = length(wo.xy);
    if l > 1e-20 { return wo.xy / l; }
    return vec2f(1.0, 0.0);
}
fn fiber_density(f: Fibers, wo: vec3f, wi: vec3f) -> f32 {
    let t = fiber_axis(wo);
    let w = vec3f(f.a * dot(wi.xy, t) + f.b * wi.z, f.a * dot(wi.xy, vec2f(-t.y, t.x)), wi.z);
    let q = f.a / max(dot(w, w), 1e-12);
    return max(w.z, 0.0) / PI * q * q;
}
/// Coat, specular, glass and fibers. The rest is diffuse.
fn probabilities(b: Bsdf, c: f32) -> vec4f {
    let a = albedo(wide_alpha(b), c);
    let coat = coat_albedo(b, c);
    let base = (b.base.x + b.base.y + b.base.z) / 3.0;
    let dielectric = dielectric_albedo(b, a, c);
    let plastic = 1.0 - b.metalness - b.transmission;
    var metal = base * a.x + a.y;
    if has_film(b) { let m = metal_fresnel(b, c); metal = (m.x + m.y + m.z) / 3.0; }
    let specular = metal * b.metalness + dielectric * plastic;
    let diffuse = base * plastic * (1.0 - dielectric) * (1.0 - b.subsurface);
    let has_sheen = any(b.sheen != vec3f(0.0));
    var sheen = 0.0;
    if has_sheen { sheen = (b.sheen.x + b.sheen.y + b.sheen.z) / 3.0 * fibers(c, b.sheen_roughness).albedo; }
    let below = 1.0 - coat;
    let sum = max(coat + (specular + diffuse + sheen + b.transmission) * below, 1e-6);
    let on = plastic > 1e-4;
    let s = vec4f(share(coat, sum, b.coat > 0.0),
        share(specular * below, sum, b.metalness > 0.0 || (on && b.f0 > 0.0)),
        share(b.transmission * below, sum, b.transmission > 0.0),
        share(sheen * below, sum, has_sheen));
    return s / max(s.x + s.y + s.z + s.w + share(diffuse * below, sum, on), 1e-6);
}
fn fresnel(voh: f32, eta: f32) -> f32 {
    let c = clamp(voh, 0.0, 1.0);
    let g2 = eta * eta - 1.0 + c * c;
    if g2 <= 0.0 { return 1.0; }
    let g = sqrt(g2);
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}
fn glass_cell(i: u32) -> f32 { return albedos[TABLE * TABLE + i / 2u][i % 2u]; }
fn glass_albedo(alpha: f32, c: f32, eta: f32) -> f32 {
    let last = f32(GLASS - 1u);
    let p = vec3f(sqrt(clamp(c, 0.0, 1.0)), sqrt(clamp(alpha, 0.0, 1.0)),
        sqrt(abs((eta - 1.0) / (eta + 1.0))) / 0.70710678) * last;
    let q = min(vec3u(p), vec3u(GLASS - 2u));
    let f = p - vec3f(q);
    let start = select(GLASS * GLASS * GLASS, 0u, eta > 1.0) + (q.z * GLASS + q.y) * GLASS + q.x;
    var planes: array<f32, 2>;
    for (var k = 0u; k < 2u; k++) {
        let i = start + k * GLASS * GLASS;
        planes[k] = mix(mix(glass_cell(i), glass_cell(i + 1u), f.x),
            mix(glass_cell(i + GLASS), glass_cell(i + GLASS + 1u), f.x), f.y);
    }
    return max(mix(planes[0], planes[1], f.z), 0.05);
}
fn root(a2: f32, c: f32) -> f32 { return sqrt(a2 + (1.0 - a2) * c * c); }
fn glass(b: Bsdf, wo: vec3f, wi: vec3f) -> Scattered {
    let a2 = b.alpha * b.alpha;
    let o = wo.z; let i = abs(wi.z);
    let masking = i * (o + root(a2, o)) / max(i * root(a2, o) + o * root(a2, i), 1e-12);
    let all = glass_albedo(b.alpha, o, b.eta);
    if wi.z > 0.0 {
        let h = normalize(wo + wi);
        let part = glass_fresnel(b, dot(wo, h));
        let p = ggx(wo, wi, h, vec2f(b.alpha)).y;
        return Scattered(part.xyz * (p * masking / all), part.w * p);
    }
    var h = normalize(wo + wi * b.eta);
    if h.z < 0.0 { h = -h; }
    let voh = dot(wo, h); let loh = dot(wi, h);
    if voh <= 0.0 || loh >= 0.0 { return Scattered(vec3f(0.0), 0.0); }
    let d = h.z * h.z * (a2 - 1.0) + 1.0;
    let seen = 2.0 * a2 / (PI * d * d) * voh / (o + root(a2, o));
    let bend = loh + voh / b.eta;
    let part = glass_fresnel(b, voh);
    let p = seen * -loh / max(bend * bend, 1e-12);
    return Scattered(sqrt(b.base) * (1.0 - part.xyz) * (p * masking / all), (1.0 - part.w) * p);
}
fn scatter(b: Bsdf, wo: vec3f, wi: vec3f) -> Scattered {
    if wo.z <= 0.0 || wi.z == 0.0 { return Scattered(vec3f(0.0), 0.0); }
    let shares = probabilities(b, wo.z);
    var f = vec3f(0.0); var density = 0.0;
    if b.transmission > 0.0 {
        let s = glass(b, wo, wi);
        f = s.f * b.transmission; density = s.density * shares.z;
    }
    if wi.z > 0.0 {
        let h = normalize(wo + wi);
        let voh = clamp(dot(wo, h), 0.0, 1.0);
        let lobe = ggx(wo, wi, h, b.alphas);
        let a = albedo(wide_alpha(b), wo.z);
        let lost = 1.0 / (a.x + a.y) - 1.0;
        let metal = metal_fresnel(b, voh) * (1.0 + b.base * lost) * b.metalness;
        let plastic = 1.0 - b.metalness - b.transmission;
        let dielectric = dielectric_fresnel(b, voh) * (1.0 + b.f0 * lost) * plastic;
        let diffuse = b.base * (plastic * (1.0 - dielectric_albedo(b, a, wo.z)) * (1.0 - b.subsurface) / PI);
        f += ((metal + dielectric) * lobe.x + diffuse) * wi.z;
        density += shares.y * lobe.y + max(1.0 - shares.x - shares.y - shares.z - shares.w, 0.0) * wi.z / PI;
    }
    if any(b.sheen != vec3f(0.0)) {
        let fluff = fibers(wo.z, b.sheen_roughness);
        f *= 1.0 - max(b.sheen.x, max(b.sheen.y, b.sheen.z)) * fluff.albedo;
        if wi.z > 0.0 {
            let p = fiber_density(fluff, wo, wi);
            f += b.sheen * (fluff.albedo * p);
            density += shares.w * p;
        }
    }
    if b.coat > 0.0 {
        f *= 1.0 - coat_albedo(b, wo.z);
        if wi.z > 0.0 {
            let h = normalize(wo + wi);
            let top = ggx(wo, wi, h, vec2f(b.coat_alpha));
            let coat = (0.04 + 0.96 * pow5(1.0 - clamp(dot(wo, h), 0.0, 1.0))) * b.coat;
            f += coat * top.x * wi.z;
            density += shares.x * top.y;
        }
    }
    return Scattered(f, density);
}
/// The direction of the next bounce, 0 when it goes to the wrong side.
fn choose(b: Bsdf, wo: vec3f) -> vec3f {
    let p = probabilities(b, wo.z);
    let pick = random();
    let r = random2();
    if pick < p.x + p.y + p.z {
        var alpha = vec2f(b.alpha);
        if pick < p.x { alpha = vec2f(b.coat_alpha); } else if pick < p.x + p.y { alpha = b.alphas; }
        let h = visible_normal(wo, alpha, r);
        let c = dot(wo, h);
        if pick >= p.x + p.y && (pick - p.x - p.y) / p.z >= glass_fresnel(b, c).w {
            let behind = sqrt(max(1.0 - (1.0 - c * c) / (b.eta * b.eta), 0.0));
            let down = h * (c / b.eta - behind) - wo / b.eta;
            return select(vec3f(0.0), down, down.z < 0.0);
        }
        let up = h * (2.0 * c) - wo;
        return select(vec3f(0.0), up, up.z > 0.0);
    }
    let even = cosine(r);
    if pick < p.x + p.y + p.z + p.w {
        let f = fibers(wo.z, b.sheen_roughness);
        let t = fiber_axis(wo);
        let flat = t * ((even.x - even.z * f.b) / f.a) + vec2f(-t.y, t.x) * (even.y / f.a);
        return normalize(vec3f(flat, even.z));
    }
    return even;
}
fn cosine(r: vec2f) -> vec3f {
    let radius = sqrt(r.x);
    return vec3f(radius * cos(TAU * r.y), radius * sin(TAU * r.y), sqrt(max(1.0 - r.x, 0.0)));
}
/// The light that goes under the surface, and how often a path should follow it.
fn light_below(b: Bsdf, c: f32) -> vec2f {
    if b.subsurface <= 0.0 || c <= 0.0 { return vec2f(0.0); }
    var light = (1.0 - b.metalness - b.transmission) * b.subsurface
        * (1.0 - dielectric_albedo(b, albedo(wide_alpha(b), c), c)) * (1.0 - coat_albedo(b, c));
    if any(b.sheen != vec3f(0.0)) {
        light *= 1.0 - max(b.sheen.x, max(b.sheen.y, b.sheen.z)) * fibers(c, b.sheen_roughness).albedo;
    }
    let part = light * max(b.base.x, max(b.base.y, b.base.z));
    return vec2f(light, min(part / (part + 0.15), 0.95));
}
fn pane(m: Material, c: f32) -> vec3f {
    let amount = clamp(m.transmission, 0.0, 1.0);
    if EFFECTS && m.marks.z > 0.0 {
        return (1.0 - film_reflectance(abs(c), vec2f(m.marks.z, clamp(m.marks.w, 1.0, 3.0)), clear_index(1.0))) * amount;
    }
    let once = fresnel(abs(c), clamp(m.ior, 1.01, 3.0));
    return vec3f((1.0 - 2.0 * once / (1.0 + once)) * amount);
}

// ---- the sky, `sky.rs`

fn panorama_uv(d: vec3f) -> vec2f {
    return vec2f(atan2(d.z, d.x) / TAU + 0.5, 0.5 - asin(clamp(d.y, -1.0, 1.0)) / PI);
}
fn turned(d: vec3f, angle: f32) -> vec3f {
    let s = sin(angle); let c = cos(angle);
    return vec3f(c * d.x + s * d.z, d.y, c * d.z - s * d.x);
}
fn panorama(d: vec3f, offset: u32) -> vec3f {
    if u.sky_size.x == 0u { return vec3f(0.0); }
    let uv = panorama_uv(turned(d, -u.turn));
    let w = i32(u.sky_size.x); let h = i32(u.sky_size.y);
    let x = uv.x * f32(w) - 0.5;
    let y = clamp(uv.y * f32(h) - 0.5, 0.0, f32(h - 1));
    let x0 = (i32(floor(x)) + w) % w; let x1 = (x0 + 1) % w;
    let y0 = i32(y); let y1 = min(y0 + 1, h - 1);
    let fx = x - floor(x);
    let top = mix(sky_texels[offset + u32(y0 * w + x0)], sky_texels[offset + u32(y0 * w + x1)], fx);
    let bottom = mix(sky_texels[offset + u32(y1 * w + x0)], sky_texels[offset + u32(y1 * w + x1)], fx);
    return mix(top, bottom, y - f32(y0)).xyz * u.sky_intensity;
}
fn sky(d: vec3f) -> vec3f {
    return panorama(d, 0u) + max(u.ambient + u.ambient_up * d.y, vec3f(0.0));
}
fn cell_angle(v: f32) -> f32 {
    return max(sin(v * PI) * (TAU / f32(GRID.x)) * (PI / f32(GRID.y)), 1e-12);
}
struct Pick { index: u32, probability: f32, inside: f32 };
fn pick_cell(start: u32, count: u32, r: f32) -> Pick {
    var low = 0u; var high = count - 1u;
    while low < high {
        let middle = (low + high) / 2u;
        if sky_cells[start + middle].y <= r { low = middle + 1u; } else { high = middle; }
    }
    while low > 0u && sky_cells[start + low].x <= 0.0 { low -= 1u; }
    var below = 0.0;
    if low > 0u { below = sky_cells[start + low - 1u].y; }
    let cell = sky_cells[start + low];
    return Pick(low, cell.x, clamp((r - below) / max(cell.y - below, 1e-20), 0.0, 0.999999));
}
/// A direction to a bright part of the sky, and its density.
fn sample_sky(r: vec2f) -> vec4f {
    let row = pick_cell(0u, GRID.y, r.y);
    let cell = pick_cell(GRID.y + row.index * GRID.x, GRID.x, r.x);
    let uv = vec2f(f32(cell.index) + cell.inside, f32(row.index) + row.inside) / vec2f(GRID);
    let azimuth = (uv.x - 0.5) * TAU; let height = (0.5 - uv.y) * PI;
    let d = vec3f(cos(height) * cos(azimuth), sin(height), cos(height) * sin(azimuth));
    return vec4f(d, row.probability * cell.probability / cell_angle(uv.y));
}
fn sky_density(d: vec3f) -> f32 {
    if (u.flags & 2u) == 0u { return 0.0; }
    let uv = panorama_uv(d);
    let x = min(u32(uv.x * f32(GRID.x)), GRID.x - 1u);
    let y = min(u32(uv.y * f32(GRID.y)), GRID.y - 1u);
    return sky_cells[y].x * sky_cells[GRID.y + y * GRID.x + x].x / cell_angle(uv.y);
}

@group(0) @binding(23) var<storage, read> toons: array<Toon>;

// ---- textures

fn texel(map: Map, x: i32, y: i32) -> vec4f {
    let c = unpack4x8unorm(texels[map.offset + u32(y) * map.width + u32(x)]);
    if map.srgb == 0u { return c; }
    let low = c.xyz / 12.92;
    let high = pow((c.xyz + 0.055) / 1.055, vec3f(2.4));
    return vec4f(select(high, low, c.xyz <= vec3f(0.04045)), c.w);
}
fn wrap(x: i32, n: i32) -> i32 { return ((x % n) + n) % n; }
fn sample_map(index: u32, at: vec2f) -> vec4f {
    let map = maps[index];
    let w = i32(map.width); let h = i32(map.height);
    let p = (at * map.repeat + map.shift) * vec2f(f32(w), f32(h)) - 0.5;
    let low = floor(p); let f = p - low;
    let x0 = wrap(i32(low.x), w); let y0 = wrap(i32(low.y), h);
    let x1 = (x0 + 1) % w; let y1 = (y0 + 1) % h;
    return mix(mix(texel(map, x0, y0), texel(map, x1, y0), f.x),
        mix(texel(map, x0, y1), texel(map, x1, y1), f.x), f.y);
}

/// The height at a place. Green has the low byte.
fn height_at(index: u32, at: vec2f) -> f32 {
    let t = sample_map(index, at);
    return (t.x * 256.0 + t.y) / 257.0;
}

// ---- the scene

struct Point {
    position: vec3f, material: u32,
    face: vec3f, copy: u32, uv: vec2f,
    normal: vec3f, color: vec4f,
    // The direction of a hair or of the marks of a brush, and how thick the hair is.
    along: vec3f, width: f32,
};
fn place(p: vec3f, copy: u32) -> vec3f {
    let q = vec4f(p, 1.0);
    return vec3f(dot(copies[copy].rows[0], q), dot(copies[copy].rows[1], q), dot(copies[copy].rows[2], q));
}
fn turn(n: vec3f, copy: u32) -> vec3f {
    let q = vec4f(n, 0.0);
    return safe_normal(vec3f(dot(copies[copy].normals[0], q), dot(copies[copy].normals[1], q), dot(copies[copy].normals[2], q)));
}
fn turn_uv(v: vec2f, by: vec2f) -> vec2f { return vec2f(by.x * v.x + by.y * v.y, by.x * v.y - by.y * v.x); }
fn point_at(hit: Hit) -> Point {
    let w1 = hit.w1; let w2 = hit.w2;
    var t = triangles[hit.triangle];
    var a = vertices[t.x]; var b = vertices[t.y]; var c = vertices[t.z];
    var side = 1.0; var tint = vec4f(1.0);
    if EFFECTS && hit.copy != 0u {
        let i = hit.copy - 1u;
        a.position = place(a.position, i); b.position = place(b.position, i); c.position = place(c.position, i);
        a.normal = turn(a.normal, i); b.normal = turn(b.normal, i); c.normal = turn(c.normal, i);
        side = copies[i].side; tint = copies[i].color; t.w = copies[i].draw;
    }
    let w0 = 1.0 - w1 - w2;
    var p: Point;
    p.position = a.position * w0 + b.position * w1 + c.position * w2;
    p.copy = hit.copy;
    p.face = normalize(cross(b.position - a.position, c.position - a.position)) * side;
    p.uv = vec2f(a.u, a.v) * w0 + vec2f(b.u, b.v) * w1 + vec2f(c.u, c.v) * w2;
    var turned_by = vec2f(1.0, 0.0);
    if EFFECTS && (materials[t.w].bits & TOON) != 0u && toons[t.w].motion.w > 0.0 {
        let motion = toons[t.w].motion;
        var speed = 1.0;
        if toons[t.w].motion_map != NONE { speed = sample_map(toons[t.w].motion_map, p.uv).z; }
        turned_by = vec2f(cos(motion.z * speed), sin(motion.z * speed));
        p.uv = turn_uv(p.uv - 0.5, turned_by) + 0.5 + motion.xy * speed;
    }
    p.color = (a.color * w0 + b.color * w1 + c.color * w2) * tint;
    p.material = t.w;
    let m = materials[t.w];
    var n = p.face;
    if (m.bits & FLAT) == 0u {
        let smooth_normal = a.normal * w0 + b.normal * w1 + c.normal * w2;
        if dot(smooth_normal, smooth_normal) > 1e-12 { n = normalize(smooth_normal); }
    }
    if EFFECTS && (m.bits & HAIR) != 0u {
        let e1 = b.position - a.position; let e2 = c.position - a.position;
        let d1 = vec2f(b.u - a.u, b.v - a.v); let d2 = vec2f(c.u - a.u, c.v - a.v);
        let along = (e2 * d1.x - e1 * d2.x) * sign(d1.x * d2.y - d1.y * d2.x);
        p.along = select(vec3f(0.0, 1.0, 0.0), normalize(along), dot(along, along) > 1e-30);
        p.width = 0.0;
        if abs(a.v - b.v) < 1e-6 { p.width = distance(a.position, b.position); }
        if abs(b.v - c.v) < 1e-6 { p.width = max(p.width, distance(b.position, c.position)); }
        if abs(a.v - c.v) < 1e-6 { p.width = max(p.width, distance(a.position, c.position)); }
    }
    if EFFECTS && m.marks.x > 0.0 {
        let d1 = vec2f(b.u - a.u, b.v - a.v); let d2 = vec2f(c.u - a.u, c.v - a.v);
        p.along = ((b.position - a.position) * d2.y - (c.position - a.position) * d1.y) * sign(d1.x * d2.y - d1.y * d2.x);
    }
    if EFFECTS && m.bump_count > 0u {
        let e1 = b.position - a.position; let e2 = c.position - a.position;
        let d1 = vec2f(b.u - a.u, b.v - a.v); let d2 = vec2f(c.u - a.u, c.v - a.v);
        var slope = vec2f(0.0);
        for (var i = m.first_bump; i < m.first_bump + m.bump_count; i++) {
            let step = 0.5 / abs(maps[i].repeat * vec2f(f32(maps[i].width), f32(maps[i].height)));
            slope += vec2f(
                height_at(i, p.uv + vec2f(step.x, 0.0)) - height_at(i, p.uv - vec2f(step.x, 0.0)),
                height_at(i, p.uv + vec2f(0.0, step.y)) - height_at(i, p.uv - vec2f(0.0, step.y)))
                * maps[i].low / (2.0 * step);
        }
        let det = d1.x * d2.y - d1.y * d2.x;
        let along_u = (e1 * d2.y - e2 * d1.y) / det; let along_v = (e2 * d1.x - e1 * d2.x) / det;
        let up = (cross(along_v, n) * slope.x + cross(n, along_u) * slope.y) / dot(cross(along_u, along_v), n);
        let bent = n - up;
        if is_finite(vec4f(bent, 0.0)) && dot(bent, bent) > 1e-12 { n = normalize(bent); }
    }
    if m.maps.w != NONE && (m.bits & HAS_UV) != 0u {
        let e1 = b.position - a.position; let e2 = c.position - a.position;
        let d1 = turn_uv(vec2f(b.u - a.u, b.v - a.v), turned_by);
        let d2 = turn_uv(vec2f(c.u - a.u, c.v - a.v), turned_by);
        let s = sign(d1.x * d2.y - d1.y * d2.x);
        let du = (e1 * d2.y - e2 * d1.y) * s; let dv = (e2 * d1.x - e1 * d2.x) * s;
        let x = sample_map(m.maps.w, p.uv).xyz * 2.0 - 1.0;
        let tangent = du - n * dot(n, du); let bitangent = dv - n * dot(n, dv);
        let bent = safe_normal(tangent) * (x.x * m.normal_scale)
            - safe_normal(bitangent) * (x.y * m.normal_scale) + n * x.z;
        if dot(bent, bent) > 1e-12 { n = normalize(bent); }
    }
    p.normal = n;
    return p;
}
fn safe_normal(v: vec3f) -> vec3f {
    let l = length(v);
    if l > 1e-20 { return v / l; }
    return vec3f(0.0);
}
/// The material at a point, with the maps of its numbers.
fn material_at(p: Point) -> Material {
    var m = materials[p.material];
    if !EFFECTS { return m; }
    for (var i = m.first_map; i < m.first_map + m.map_count; i++) {
        let low = maps[i].low;
        let x = low + (1.0 - low) * sample_map(i, p.uv)[maps[i].channel];
        switch maps[i].value {
            case 0u: { m.roughness *= x; }
            case 1u: { m.metalness *= x; }
            case 2u: { m.specular *= x; }
            case 3u: { m.transmission *= x; }
            case 4u: { m.subsurface *= x; }
            case 5u: { m.sheen *= x; }
            case 6u: { m.sheen_roughness *= x; }
            case 7u: { m.coat *= x; }
            case 8u: { m.coat_roughness *= x; }
            case 9u: { m.marks.x *= x; }
            default: { m.marks.z *= x; }
        }
    }
    return m;
}
/// The base color and the opacity.
fn base_color(p: Point) -> vec4f {
    let m = materials[p.material];
    var c = m.color;
    if (m.bits & HAS_COLOR) != 0u { c *= p.color; }
    if (m.bits & HAS_UV) != 0u && m.maps.x != NONE { c *= sample_map(m.maps.x, p.uv); }
    if (m.bits & BLENDED) == 0u { c.w = 1.0; }
    return vec4f(c.xyz, clamp(c.w, 0.0, 1.0));
}
/// The light that the point sends against `direction`.
fn emitted(p: Point, base: vec3f, direction: vec3f) -> vec3f {
    let m = materials[p.material];
    var light = m.emissive;
    if (m.bits & HAS_UV) != 0u && m.maps.y != NONE { light *= sample_map(m.maps.y, p.uv).xyz; }
    if m.shading == 1u { light += base; }
    let front = dot(p.face, direction) < 0.0;
    if m.side == 2u || front == (m.side == 0u) { return light; }
    return vec3f(0.0);
}
fn surface(m: Material, p: Point, base: vec3f, entering: bool) -> Bsdf {
    var metalness = m.metalness; var roughness = m.roughness;
    if (m.bits & HAS_UV) != 0u && m.maps.z != NONE {
        let t = sample_map(m.maps.z, p.uv);
        roughness *= t.y; metalness *= t.z;
    }
    let r = clamp(roughness, 0.045, 1.0); let c = clamp(m.coat_roughness, 0.045, 1.0);
    let ior = clamp(m.ior, 1.0, 3.0);
    let f0 = (ior - 1.0) / (ior + 1.0);
    var b = Bsdf(clamp(base, vec3f(0.0), vec3f(1.0)), clamp(metalness, 0.0, 1.0), r * r,
        f0 * f0 * clamp(m.specular, 0.0, 1.0), clamp(m.coat, 0.0, 1.0), c * c, 0.0, 1.5,
        clamp(m.subsurface, 0.0, 1.0), clamp(m.sheen, vec3f(0.0), vec3f(1.0)), m.sheen_roughness,
        vec2f(r * r), vec2f(0.0));
    if EFFECTS {
        let aspect = sqrt(1.0 - 0.9 * clamp(m.marks.x, 0.0, 1.0));
        b.alphas = clamp(vec2f(b.alpha / aspect, b.alpha * aspect), vec2f(0.002025), vec2f(1.0));
        b.film = vec2f(m.marks.z, clamp(m.marks.w, 1.0, 3.0));
    }
    if m.transmission <= 0.0 { return b; }
    if (m.bits & THIN) != 0u {
        if m.transmission >= 1.0 {
            b = exit_bsdf();
            b.metalness = 1.0; b.alpha = r * r; b.alphas = vec2f(r * r);
        }
        return b;
    }
    b.transmission = clamp(m.transmission, 0.0, 1.0) * (1.0 - b.metalness);
    var ior_here = m.ior;
    if EFFECTS && wave > 0.0 && m.dispersion > 0.0 {
        let bend = 523655.0 / (wave * wave) - 1.5168;
        ior_here = max(m.ior + (m.ior - 1.0) * m.dispersion * 0.05 * bend, 1.0);
    }
    let index = clamp(ior_here, 1.01, 3.0);
    b.eta = select(1.0 / index, index, entering);
    if !entering && b.transmission > 0.0 { b.coat = 0.0; }
    return b;
}

// `copy` is 0 for a triangle in world space, and 1 for the first copy.
struct Hit { t: f32, triangle: u32, w1: f32, w2: f32, copy: u32 };
// naga writes invalid Metal code for a ray query that is declared in a loop, so all of them
// are in functions of their own.
const SURFACES = 1u; const PARTICLES = 2u; const CATCHERS = 4u;
fn nearest_in(which: u32, origin: vec3f, direction: vec3f, start: f32, end: f32) -> Hit {
    var query: ray_query;
    rayQueryInitialize(&query, scene, RayDesc(0u, which, start, end, origin, direction));
    while rayQueryProceed(&query) {}
    let hit = rayQueryGetCommittedIntersection(&query);
    if hit.kind == RAY_QUERY_INTERSECTION_NONE { return Hit(end, NONE, 0.0, 0.0, 0u); }
    var first = 0u; let copy = hit.instance_custom_data;
    if EFFECTS && copy != 0u { first = copies[copy - 1u].first; }
    return Hit(hit.t, first + hit.primitive_index, hit.barycentrics.x, hit.barycentrics.y, copy);
}
fn nearest(origin: vec3f, direction: vec3f, start: f32, end: f32) -> Hit {
    return nearest_in(SURFACES, origin, direction, start, end);
}
fn is_blocked(origin: vec3f, direction: vec3f, end: f32) -> bool {
    var query: ray_query;
    rayQueryInitialize(&query, scene, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, SURFACES, 0.0, end, origin, direction));
    while rayQueryProceed(&query) {}
    return rayQueryGetCommittedIntersection(&query).kind != RAY_QUERY_INTERSECTION_NONE;
}
fn beyond(t: f32) -> f32 { return t * 1.000002 + 1e-6; }

fn is_culled(hit: Hit, direction: vec3f) -> bool {
    let t = triangles[hit.triangle];
    let a = vertices[t.x].position;
    var n = cross(vertices[t.y].position - a, vertices[t.z].position - a);
    var side = materials[t.w].side;
    if EFFECTS && hit.copy != 0u {
        // Only the sign matters, which the matrix for normals keeps.
        n = turn(n, hit.copy - 1u);
        side = materials[copies[hit.copy - 1u].draw].side;
    }
    return side != 2u && (dot(n, direction) < 0.0) != (side == 0u);
}
/// The shadow catcher that the camera sees on the ray.
fn find_catcher(origin: vec3f, direction: vec3f, end: f32) -> Hit {
    var start = 0.0;
    for (var i = 0u; i < 64u; i++) {
        var hit = nearest_in(CATCHERS, origin, direction, start, end);
        if hit.triangle == NONE { break; }
        hit.triangle += u.solid;
        if !is_culled(hit, direction) { return hit; }
        start = beyond(hit.t);
    }
    return Hit(end, NONE, 0.0, 0.0, 0u);
}
// The ray comes from a drawing, and does not see others.
var<private> ghost: bool;
/// Whether a ray passes the surface: the camera does not see the culled side, and other rays do not
/// see outlines.
fn is_passed(hit: Hit, direction: vec3f, camera_ray: bool) -> bool {
    if camera_ray { return is_culled(hit, direction); }
    if hit.copy != 0u { return false; }
    let bits = materials[triangles[hit.triangle].w].bits;
    return (bits & INK) != 0u || (ghost && (bits & TOON) != 0u);
}
fn lift_from(place_: vec3f, corner: vec3f, normal: vec3f, face: vec3f) -> vec3f {
    if dot(normal, normal) < 1e-12 { return vec3f(0.0); }
    var n = normalize(normal);
    n = select(n, -n, dot(n, face) < 0.0);
    return -n * min(dot(place_ - corner, n), 0.0);
}
/// `lifted` in `mod.rs`.
fn lifted(hit: Hit, p: Point, face: vec3f) -> vec3f {
    if (materials[p.material].bits & FLAT) != 0u { return p.position; }
    let t = triangles[hit.triangle];
    let a = vertices[t.x]; let b = vertices[t.y]; let c = vertices[t.z];
    let q = p.position;
    return q + lift_from(q, a.position, a.normal, face) * (1.0 - hit.w1 - hit.w2)
        + lift_from(q, b.position, b.normal, face) * hit.w1 + lift_from(q, c.position, c.normal, face) * hit.w2;
}
/// The nearest surface that a ray stops at.
fn find(origin: vec3f, direction: vec3f, end: f32, camera_ray: bool) -> Hit {
    var hit = nearest(origin, direction, 0.0, end);
    if (u.flags & select(64u, 8u, camera_ray)) == 0u { return hit; }
    for (var i = 0u; i < 256u && hit.triangle != NONE; i++) {
        if !is_passed(hit, direction, camera_ray) { break; }
        hit = nearest(origin, direction, beyond(hit.t), end);
    }
    return hit;
}
/// The part of the light that gets through what lies on the ray.
fn visibility(origin: vec3f, direction: vec3f, end: f32) -> vec3f {
    var light = through_surfaces(origin, direction, end);
    if !EFFECTS || all(light == vec3f(0.0)) { return light; }
    if (u.flags & 16u) != 0u { light *= clearness(origin, direction, end); }
    if u.volumes > 0u && any(light != vec3f(0.0)) { light *= through_smoke(origin, direction, end); }
    return light;
}
fn through_surfaces(origin: vec3f, direction: vec3f, end: f32) -> vec3f {
    if (u.flags & 4u) == 0u && !(EFFECTS && ghost) { return vec3f(select(1.0, 0.0, is_blocked(origin, direction, end))); }
    var light = vec3f(1.0); var start = 0.0;
    for (var i = 0u; i < 256u; i++) {
        let hit = nearest(origin, direction, start, end);
        if hit.triangle == NONE { return light; }
        let p = point_at(hit);
        let m = materials[p.material];
        let bits = m.bits;
        if (bits & CASTS) != 0u && (bits & ADDITIVE) == 0u && !(EFFECTS && ghost && ((bits & TOON) != 0u || m.shading == 1u)) {
            let base = base_color(p);
            if (bits & BLENDED) != 0u { light *= 1.0 - base.w; }
            if (bits & THIN) != 0u { light *= base.xyz * pane(material_at(p), dot(p.face, direction)); }
            if (bits & (BLENDED | THIN)) == 0u || max(light.x, max(light.y, light.z)) <= 1e-3 {
                return vec3f(0.0);
            }
        }
        start = beyond(hit.t);
    }
    return light;
}

// ---- particles, `haze.rs`

struct Met { index: u32, along: f32, past: f32, part: f32, exit: f32 };
fn particle_glow(x: f32) -> f32 {
    let falloff = 1.0 - clamp((x - 0.3) / 0.7, 0.0, 1.0);
    return falloff * falloff;
}
/// The next particle whose middle the ray passes before `end`.
fn next_particle(origin: vec3f, direction: vec3f, after: f32, end: f32) -> Met {
    var start = after;
    for (var i = 0u; i < 2048u; i++) {
        let hit = nearest_in(PARTICLES, origin, direction, start, end + u.reach);
        if hit.triangle == NONE { break; }
        start = beyond(hit.t);
        // The sides of an octahedron. The ray leaves through this one, or enters.
        let side = select(vec3f(1.0), vec3f(-1.0), (vec3u(hit.triangle) & vec3u(1u, 2u, 4u)) != vec3u(0u));
        if dot(side, direction) <= 0.0 { continue; }
        let index = hit.triangle / 8u;
        let p = particles[index];
        let to = p.position - origin;
        let along = dot(to, direction);
        let past = length(to - direction * along);
        let part = particle_glow(past / p.size);
        if along > 0.0 && along < end && part > 0.0 { return Met(index, along, past, part, start); }
    }
    return Met(NONE, 0.0, 0.0, 0.0, 0.0);
}
fn particle_density(p: Particle, along: f32, past: f32) -> f32 {
    let distance2 = along * along + past * past;
    let distance = sqrt(distance2);
    if along <= 1e-6 * distance || distance * past > p.size * along { return 0.0; }
    let far = distance2 / along;
    return p.probability / (PI * p.size * p.size) * far * far / (along / distance);
}
/// The light of the particles before `end`, and what gets through them.
fn haze(origin: vec3f, direction: vec3f, end: f32, travelled: f32, density: f32) -> vec4f {
    var light = vec3f(0.0); var clear = 1.0; var start = 0.0;
    for (var i = 0u; i < 1024u; i++) {
        let met = next_particle(origin, direction, start, end);
        if met.index == NONE { break; }
        start = met.exit;
        let p = particles[met.index];
        light += p.color * (met.part * clear
            * mis(density, particle_density(p, met.along + travelled, met.past)));
        if p.additive == 0u { clear *= 1.0 - met.part * p.opacity; }
    }
    return vec4f(light, clear);
}
fn clearness(origin: vec3f, direction: vec3f, end: f32) -> f32 {
    var clear = 1.0; var start = 0.0;
    for (var i = 0u; i < 1024u; i++) {
        let met = next_particle(origin, direction, start, end);
        if met.index == NONE { break; }
        start = met.exit;
        let p = particles[met.index];
        if p.additive == 0u { clear *= 1.0 - met.part * p.opacity; }
    }
    return clear;
}
/// Moves a point off its surface to the side that `direction` goes.
fn offset_point(p: vec3f, face: vec3f, direction: vec3f) -> vec3f {
    let n = select(face, -face, dot(face, direction) < 0.0);
    let steps = vec3i(256.0 * n);
    let moved = bitcast<vec3f>(bitcast<vec3i>(p) + select(steps, -steps, p < vec3f(0.0)));
    return select(moved, p + n / 65536.0, abs(p) < vec3f(1.0 / 32.0));
}

// ---- light transport, `mod.rs`

struct Frame { t: vec3f, b: vec3f, n: vec3f, face: vec3f, wo: vec3f, bsdf: Bsdf };
fn to_local(f: Frame, v: vec3f) -> vec3f { return vec3f(dot(v, f.t), dot(v, f.b), dot(v, f.n)); }
// Air that catches light, `air.rs`
/// The part of a ray before `end` that is in the air. Empty when the second is not larger.
fn air_inside(origin: vec3f, direction: vec3f, end: f32) -> vec2f {
    let a = (u.air_min - origin) / direction;
    let b = (u.air_max - origin) / direction;
    let low = min(a, b); let high = max(a, b);
    return vec2f(max(max(low.x, max(low.y, low.z)), 0.0), min(min(high.x, min(high.y, high.z)), end));
}
fn air_clearness(origin: vec3f, direction: vec3f, end: f32) -> f32 {
    if !EFFECTS || u.air_density <= 0.0 { return 1.0; }
    let part = air_inside(origin, direction, end);
    if part.y <= part.x { return 1.0; }
    return exp(-u.air_density * (part.y - part.x));
}
fn air_angles(lamp: vec3f, origin: vec3f, direction: vec3f, part: vec2f) -> vec4f {
    let to = lamp - origin;
    let nearest_at = dot(to, direction);
    let height = max(length(to - direction * nearest_at), 1e-4);
    return vec4f(atan((part - nearest_at) / height), height, nearest_at);
}
/// A place on the ray to look for light, and its density.
fn air_sample(origin: vec3f, direction: vec3f, part: vec2f, r: vec2f) -> vec2f {
    var lamps = 0u;
    for (var i = 0u; i < u.lights; i++) { if lights[i].kind != 0u { lamps++; } }
    let extent = part.y - part.x;
    let all = 1.0 - exp(-u.air_density * extent);
    let thin = u.air_density * extent < 1e-3;
    let near_lamps = select(0.0, 0.5, lamps > 0u);
    var t = part.x;
    if r.y >= near_lamps {
        if thin { t += r.x * extent; } else { t -= log(1.0 - r.x * all) / u.air_density; }
    } else {
        var which = min(u32(r.y / near_lamps * f32(lamps)), lamps - 1u);
        for (var i = 0u; i < u.lights; i++) {
            if lights[i].kind == 0u { continue; }
            if which == 0u {
                let a = air_angles(lights[i].position, origin, direction, part);
                t = a.w + a.z * tan(a.x + (a.y - a.x) * r.x);
                break;
            }
            which--;
        }
    }
    t = clamp(t, part.x, part.y);
    var density = u.air_density * exp(-u.air_density * (t - part.x)) / all;
    if thin { density = 1.0 / extent; }
    density *= 1.0 - near_lamps;
    for (var i = 0u; i < u.lights; i++) {
        if lights[i].kind == 0u { continue; }
        let a = air_angles(lights[i].position, origin, direction, part);
        let away = t - a.w;
        density += near_lamps / f32(lamps) * a.z / (max(a.y - a.x, 1e-6) * (a.z * a.z + away * away));
    }
    return vec2f(t, density);
}
// Whether light goes on ahead in the air or the smoke where the path is.
var<private> forward: f32;
fn air_phase(c: f32) -> f32 {
    let g = forward;
    let d = max(1.0 + g * g - 2.0 * g * c, 1e-6);
    return (1.0 - g * g) / (4.0 * PI * d * sqrt(d));
}
fn air_turn(direction: vec3f, r: vec2f) -> vec3f {
    let g = forward;
    var c = 1.0 - 2.0 * r.x;
    if abs(g) >= 1e-3 {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * r.x);
        c = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
    }
    let s = sqrt(max(1.0 - c * c, 0.0));
    let axes = basis(direction);
    return axes.t * (s * cos(TAU * r.y)) + axes.b * (s * sin(TAU * r.y)) + direction * c;
}

// ---- smoke, `smoke.rs`

var<private> dice: u32;
fn start_dice() { dice = hash(hash(rng_pixel ^ 0x6d2b79f5u) ^ rng_sample); }
fn roll() -> vec2f {
    let a = hash(dice);
    dice = hash(a + 1u);
    return vec2f(f32(a >> 8u), f32(dice >> 8u)) / 16777216.0;
}
struct March { volume: u32, origin: vec3f, direction: vec3f, at: f32, end: f32 };
fn start_march(volume: u32, from_: vec3f, to: vec3f, end: f32) -> March {
    let v = volumes[volume].rows;
    let o = vec4f(from_, 1.0); let d = vec4f(to, 0.0);
    let origin = vec3f(dot(v[0], o), dot(v[1], o), dot(v[2], o));
    let direction = vec3f(dot(v[0], d), dot(v[1], d), dot(v[2], d));
    let a = -origin / direction;
    let b = (vec3f(volumes[volume].size) - origin) / direction;
    let low = min(a, b); let high = max(a, b);
    return March(volume, origin, direction, max(max(low.x, max(low.y, low.z)), 0.0),
        min(min(high.x, min(high.y, high.z)), end));
}
/// The end of the next part of the ray, and the largest density and heat there.
fn next_part(m: March) -> vec3f {
    let last = vec3f(volumes[m.volume].blocks) - 1.0;
    let ahead = m.at + 1e-3 / length(m.direction);
    let block = clamp(floor((m.origin + m.direction * ahead) / 8.0), vec3f(0.0), last);
    let sides = (block + select(vec3f(0.0), vec3f(1.0), m.direction > vec3f(0.0))) * 8.0;
    let ways = select((sides - m.origin) / m.direction, vec3f(1e30), m.direction == vec3f(0.0));
    let end = min(max(min(ways.x, min(ways.y, ways.z)), ahead), m.end);
    let b = vec3u(block); let n = volumes[m.volume].blocks;
    return vec3f(end, cell_blocks[volumes[m.volume].first_block + (b.z * n.y + b.y) * n.x + b.x]);
}
fn cell_at(volume: u32, at: vec3i) -> vec2f {
    let n = volumes[volume].size;
    let c = vec3u(clamp(at, vec3i(0), vec3i(n) - 1));
    return unpack2x16float(cells[volumes[volume].first_cell + (c.z * n.y + c.y) * n.x + c.x]);
}
/// The density and the heat on the ray.
fn smoke_at(m: March, t: f32) -> vec2f {
    let p = m.origin + m.direction * t - 0.5;
    let low = floor(p); let f = p - low; let c = vec3i(low);
    let a = mix(mix(cell_at(m.volume, c), cell_at(m.volume, c + vec3i(1, 0, 0)), f.x),
        mix(cell_at(m.volume, c + vec3i(0, 1, 0)), cell_at(m.volume, c + vec3i(1, 1, 0)), f.x), f.y);
    let b = mix(mix(cell_at(m.volume, c + vec3i(0, 0, 1)), cell_at(m.volume, c + vec3i(1, 0, 1)), f.x),
        mix(cell_at(m.volume, c + vec3i(0, 1, 1)), cell_at(m.volume, c + vec3i(1, 1, 1)), f.x), f.y);
    return mix(a, b, f.z);
}
/// Where light meets something before `end`, or `end`.
fn meet_smoke(volume: u32, from_: vec3f, to: vec3f, end: f32, r: f32) -> f32 {
    var m = start_march(volume, from_, to, end);
    let scale = volumes[volume].density;
    var left = -log(1.0 - r);
    while m.at < m.end {
        let part = next_part(m);
        let most = part.y * scale;
        var a = m.at;
        while most > 0.0 {
            let way = left / most;
            if a + way >= part.x { left -= (part.x - a) * most; break; }
            a += way;
            let q = roll();
            if q.x * most < smoke_at(m, a).x * scale { return a; }
            left = -log(1.0 - q.y);
        }
        m.at = part.x;
    }
    return end;
}
/// The part of the light that gets through all smoke before `end`.
fn through_smoke(from_: vec3f, to: vec3f, end: f32) -> f32 {
    if !EFFECTS { return 1.0; }
    var all = 1.0;
    for (var i = 0u; i < u.volumes; i++) { all *= smoke_clearness(i, from_, to, end); }
    return all;
}
fn smoke_clearness(volume: u32, from_: vec3f, to: vec3f, end: f32) -> f32 {
    var m = start_march(volume, from_, to, end);
    if m.at >= m.end { return 1.0; }
    let scale = volumes[volume].density;
    var clear = 1.0;
    var left = -log(1.0 - roll().x);
    while m.at < m.end {
        let part = next_part(m);
        let most = part.y * scale;
        var a = m.at;
        while most > 0.0 {
            let way = left / most;
            if a + way >= part.x { left -= (part.x - a) * most; break; }
            a += way;
            clear *= 1.0 - smoke_at(m, a).x * scale / most;
            let q = roll();
            if clear < 0.1 {
                if q.x < 0.5 { return 0.0; }
                clear *= 2.0;
            }
            left = -log(1.0 - q.y);
        }
        m.at = part.x;
    }
    return clear;
}
/// The light of a fire on the ray before `end`.
fn fire_glow(volume: u32, from_: vec3f, to: vec3f, end: f32) -> vec3f {
    var light = vec3f(0.0);
    var m = start_march(volume, from_, to, end);
    if m.at >= m.end { return light; }
    var left = -log(1.0 - roll().x);
    while m.at < m.end {
        let part = next_part(m);
        let often = part.z * volumes[volume].looks;
        var a = m.at;
        while often > 0.0 {
            let way = left / often;
            if a + way >= part.x { left -= (part.x - a) * often; break; }
            a += way;
            let x = clamp(smoke_at(m, a).y, 0.0, 1.0) * 31.0;
            let i = min(u32(x), 30u);
            light += mix(volumes[volume].ramp[i], volumes[volume].ramp[i + 1u], x - f32(i)).xyz / often;
            left = -log(1.0 - roll().x);
        }
        m.at = part.x;
    }
    return light;
}

// ---- hair, `hair.rs`

struct Hair {
    along: vec3f, toward: vec3f, across: vec3f,
    sin_out: f32, cos_out: f32, around: f32, outside: f32, inside: f32,
    variance: f32,
    light: array<vec3f, 4>,
    chance: vec4f,
};
var<private> hair: Hair;
var<private> hair_width: f32;
// What catches the light is `hair`.
var<private> is_hair: bool;
// Or a drawing in the light from all around, and how even that is.
var<private> evenness: f32;
var<private> is_drawn: bool;

fn make_hair(along: vec3f, wo: vec3f, place: f32, color: vec3f, roughness: f32) {
    let ior = 1.55;
    let sin_out = clamp(dot(wo, along), -1.0, 1.0);
    let cos_out = sqrt(max(1.0 - sin_out * sin_out, 0.0));
    let r = clamp(roughness, 0.05, 1.0);
    let spread_along = 0.726 * r + 0.812 * r * r + 3.7 * pow(r, 20.0);
    let d = 5.969 + r * (-0.215 + r * (2.532 + r * (-10.73 + r * (5.574 + r * 0.245))));
    let part = log(clamp(color, vec3f(1e-3), vec3f(1.0))) / d;
    let h = clamp(place, -0.9999, 0.9999);
    let sin_t = sin_out / ior;
    let cos_t = sqrt(max(1.0 - sin_t * sin_t, 0.0));
    let h_t = h * cos_out / sqrt(ior * ior - sin_out * sin_out);
    let through = 2.0 * sqrt(max(1.0 - h_t * h_t, 0.0)) / cos_t;
    let left = exp(-part * part * through);
    let f = fresnel(cos_out * sqrt(1.0 - h * h), ior);
    let once = left * ((1.0 - f) * (1.0 - f));
    let back = once * left * f;
    let rest = back * left * f / max(1.0 - left * f, vec3f(1e-6));
    hair.along = along;
    hair.toward = safe_normal(wo - along * sin_out);
    if dot(hair.toward, hair.toward) < 0.5 { hair.toward = basis(along).t; }
    hair.across = cross(along, hair.toward);
    hair.sin_out = sin_out; hair.cos_out = cos_out;
    hair.variance = spread_along * spread_along;
    hair.around = sqrt(PI / 8.0) * (0.265 * r + 1.194 * r * r + 5.372 * pow(r, 22.0));
    hair.outside = asin(h); hair.inside = asin(h_t);
    hair.light = array<vec3f, 4>(vec3f(f), once, back, rest);
    let one = vec3f(1.0);
    let sums = vec4f(3.0 * f, dot(once, one), dot(back, one), dot(rest, one));
    hair.chance = sums / max(sums.x + sums.y + sums.z + sums.w, 1e-9);
}
fn hair_variance(p: u32) -> f32 {
    return hair.variance * array<f32, 4>(1.0, 0.25, 4.0, 4.0)[p];
}
fn hair_tilted(p: u32) -> vec2f {
    let tilt = 0.034906585;
    let turn = array<f32, 4>(2.0 * tilt, -tilt, -4.0 * tilt, 0.0)[p];
    let s = sin(turn); let c = cos(turn);
    return vec2f(hair.sin_out * c + hair.cos_out * s, abs(hair.cos_out * c - hair.sin_out * s));
}
fn hair_turned(p: u32) -> f32 {
    return 2.0 * f32(p) * hair.inside - 2.0 * hair.outside + f32(p) * PI;
}
fn bessel(x: f32) -> f32 {
    let q = x * x * 0.25;
    var sum = 1.0; var term = 1.0;
    for (var i = 1u; i < 12u; i++) { term *= q / f32(i * i); sum += term; }
    return sum;
}
fn longitudinal(sin_in: f32, cos_in: f32, o: vec2f, v: f32) -> f32 {
    let a = cos_in * o.y / v; let b = sin_in * o.x / v;
    if v <= 0.1 {
        var l = log(bessel(min(a, 12.0)));
        if a > 12.0 { l = a + 0.5 * (1.0 / (8.0 * a) - log(TAU) - log(a)); }
        return exp(l - b - 1.0 / v + 0.6931472 + log(0.5 / v));
    }
    return exp(-b) * bessel(a) / (sinh(1.0 / v) * 2.0 * v);
}
fn sum_up_to(x: f32, s: f32) -> f32 { return 1.0 / (1.0 + exp(-x / s)); }
fn scatter_hair(wi: vec3f) -> Scattered {
    let sin_in = clamp(dot(wi, hair.along), -1.0, 1.0);
    let cos_in = sqrt(max(1.0 - sin_in * sin_in, 0.0));
    let angle = atan2(dot(wi, hair.across), dot(wi, hair.toward));
    var found = Scattered(vec3f(0.0), 0.0);
    let whole = 1.0 - 2.0 * sum_up_to(-PI, hair.around);
    for (var p = 0u; p < 4u; p++) {
        var n = 1.0 / TAU;
        if p < 3u {
            let away = angle - hair_turned(p);
            let x = away - TAU * floor((away + PI) / TAU);
            let e = exp(-abs(x) / hair.around);
            n = e / (hair.around * (1.0 + e) * (1.0 + e)) / whole;
        }
        n *= longitudinal(sin_in, cos_in, hair_tilted(p), hair_variance(p));
        found.f += hair.light[p] * n;
        found.density += hair.chance[p] * n;
    }
    return found;
}
fn choose_hair(which: f32, r: vec2f, around: f32) -> vec3f {
    var p = 0u; var rest = which;
    while p < 3u && rest >= hair.chance[p] { rest -= hair.chance[p]; p++; }
    let v = hair_variance(p);
    let o = hair_tilted(p);
    let x = max(r.x, 1e-5);
    let c = clamp(1.0 + v * log(x + (1.0 - x) * exp(-2.0 / v)), -1.0, 1.0);
    let s = sqrt(max(1.0 - c * c, 0.0));
    let sin_in = clamp(-c * o.x + s * cos(TAU * r.y) * o.y, -1.0, 1.0);
    let cos_in = sqrt(max(1.0 - sin_in * sin_in, 0.0));
    var angle = TAU * around;
    if p < 3u {
        let low = sum_up_to(-PI, hair.around);
        let t = around * (1.0 - 2.0 * low) + low;
        angle = hair_turned(p) + clamp(-hair.around * log(1.0 / t - 1.0), -PI, PI);
    }
    return hair.along * sin_in + (hair.toward * cos(angle) + hair.across * sin(angle)) * cos_in;
}
/// Where light goes on from a surface. Light that goes through a hair starts behind it.
fn leave(p: vec3f, face: vec3f, direction: vec3f) -> vec3f {
    if EFFECTS && is_hair && dot(direction, face) < 0.0 {
        let c = dot(hair.along, direction);
        return offset_point(p + direction * (hair_width / sqrt(max(1.0 - c * c, 0.01))), face, direction);
    }
    return offset_point(p, face, direction);
}

// A shadow catcher takes light as white paper does.
var<private> is_paper: bool;
// What catches the light is the air. `Frame::wo` is the direction in which it goes to the eye.
var<private> is_air: bool;
fn scatter_world(f: Frame, wi: vec3f) -> Scattered {
    if EFFECTS && is_hair { return scatter_hair(wi); }
    if EFFECTS && is_drawn {
        let p = evenness / (4.0 * PI) + (1.0 - evenness) * max(dot(wi, f.n), 0.0) / PI;
        return Scattered(vec3f(p), p);
    }
    if EFFECTS && is_air {
        let p = air_phase(dot(f.wo, wi));
        return Scattered(vec3f(p), p);
    }
    if EFFECTS && is_paper { return Scattered(vec3f(max(dot(f.face, wi), 0.0) / PI), 0.0); }
    let local = to_local(f, wi);
    if dot(wi, f.face) * local.z <= 0.0 { return Scattered(vec3f(0.0), 0.0); }
    return scatter(f.bsdf, f.wo, local);
}
fn attenuation(distance: f32, cutoff: f32, decay: f32) -> f32 {
    let d = max(distance, 0.01);
    var a = 1.0 / pow(d, decay);
    if decay == 2.0 { a = 1.0 / (d * d); }
    if cutoff > 0.0 {
        let q = distance / cutoff;
        let x = clamp(1.0 - q * q * q * q, 0.0, 1.0);
        a *= x * x;
    }
    return a;
}
// `lamp.rs`
struct Lamp { direction: vec3f, distance: f32, color: vec3f, height: f32 };
fn view_lamp(light: Light, origin: vec3f) -> Lamp {
    if light.kind == 0u { return Lamp(-light.direction, 1e30, light.color, light.size); }
    let to = light.position - origin;
    let distance = length(to);
    var lamp = Lamp(to / max(distance, 1e-6), distance, light.color, 0.0);
    if light.size < distance {
        let s = light.size / max(distance, 1e-6);
        lamp.height = s * s / (1.0 + sqrt(1.0 - s * s));
    }
    lamp.color *= attenuation(distance, light.cutoff, light.decay);
    if light.kind == 2u {
        lamp.color *= smoothstep(light.cos_outer, light.cos_inner, dot(-lamp.direction, light.direction));
    }
    return lamp;
}
/// The density of a direction to the lamp, `CERTAIN` for a lamp without a size.
fn lamp_density(lamp: Lamp) -> f32 {
    if lamp.height <= 0.0 { return CERTAIN; }
    return 1.0 / (TAU * lamp.height);
}
fn met_lamps(origin: vec3f, direction: vec3f, travelled: f32, end: f32, density: f32) -> vec3f {
    var sum = vec3f(0.0);
    for (var i = 0u; i < u.lights; i++) {
        if lights[i].size <= 0.0 { continue; }
        let lamp = view_lamp(lights[i], origin);
        let away = direction - lamp.direction;
        let near_end = lamp.distance >= 1e30 || lamp.distance > travelled;
        if near_end && lamp.distance <= travelled + end && lamp.height > 0.0 && dot(away, away) < 2.0 * lamp.height {
            let p = lamp_density(lamp);
            sum += lamp.color * (p * mis(density, p));
        }
    }
    return sum;
}
fn lit(origin: vec3f, f: Frame, direction: vec3f, distance: f32, shadows: bool) -> vec3f {
    if !shadows { return vec3f(1.0); }
    return visibility(leave(origin, f.face, direction), direction, distance);
}
// The light of `direct` without anything in the way.
var<private> open_light: vec3f;
fn direct(p: Point, f: Frame, shadows: bool, with_lamps: bool, env_intensity: f32) -> vec3f {
    var sum = vec3f(0.0);
    open_light = vec3f(0.0);
    for (var i = 0u; i < u.lights; i++) {
        let lamp = view_lamp(lights[i], p.position);
        let axes = basis(lamp.direction);
        let d = cone(random2(), lamp.height);
        if !with_lamps { continue; }
        let direction = axes.t * d.x + axes.b * d.y + lamp.direction * d.z;
        let s = scatter_world(f, direction);
        let c = s.f * lamp.color * air_clearness(p.position, direction, lamp.distance)
            * mis(lamp_density(lamp), s.density);
        if EFFECTS { open_light += c; }
        if any(c != vec3f(0.0)) { sum += c * lit(p.position, f, direction, lamp.distance, shadows); }
    }
    if u.emitters > 0u {
        let r = random();
        var low = 0u; var high = u.emitters - 1u;
        while low < high {
            let middle = (low + high) / 2u;
            if emitters[middle].cumulative <= r { low = middle + 1u; } else { high = middle; }
        }
        let e = emitters[low];
        let q = random2();
        let radius = sqrt(q.x);
        let target_point = point_at(Hit(0.0, e.triangle, radius * (1.0 - q.y), radius * q.y, 0u));
        let to = target_point.position - p.position;
        let distance = length(to);
        let direction = to / max(distance, 1e-12);
        let c = abs(dot(target_point.face, direction));
        if c > 1e-6 && distance > 1e-6 {
            let density = e.probability / e.area * distance * distance / c;
            let base = base_color(target_point);
            let s = scatter_world(f, direction);
            let light = s.f * emitted(target_point, base.xyz, direction)
                * (base.w * mis(density, s.density) / density
                    * air_clearness(p.position, direction, distance * (1.0 - 1e-3)));
            if EFFECTS { open_light += light; }
            if any(light != vec3f(0.0)) {
                sum += light * lit(p.position, f, direction, distance * (1.0 - 1e-3), shadows);
            }
        }
    }
    if EFFECTS && (u.flags & 32u) != 0u {
        let r = random(); let q = random2();
        var low = 0u; var high = u.particles - 1u;
        while low < high {
            let middle = (low + high) / 2u;
            if particles[middle].cumulative <= r { low = middle + 1u; } else { high = middle; }
        }
        let e = particles[low];
        let to = e.position - p.position;
        let distance = length(to);
        if distance >= 1e-6 {
            let axes = basis(to / distance);
            let radius = sqrt(q.x) * e.size;
            let direction = normalize(to + (axes.t * cos(q.y * TAU) + axes.b * sin(q.y * TAU)) * radius);
            let along = dot(to, direction);
            let past = length(to - direction * along);
            let density = particle_density(e, along, past);
            if density > 0.0 {
                let s = scatter_world(f, direction);
                let light = s.f * e.color * air_clearness(p.position, direction, along * (1.0 - 1e-3))
                    * (particle_glow(past / e.size) * mis(density, s.density) / density);
                open_light += light;
                if any(light != vec3f(0.0)) {
                    sum += light * lit(p.position, f, direction, along * (1.0 - 1e-3), shadows);
                }
            }
        }
    }
    if (u.flags & 2u) != 0u {
        let d = sample_sky(random2());
        let s = scatter_world(f, d.xyz);
        if d.w > 0.0 && any(s.f != vec3f(0.0)) {
            let light = s.f * sky(d.xyz) * (env_intensity * mis(d.w, s.density) / d.w
                * air_clearness(p.position, d.xyz, 1e30));
            if EFFECTS { open_light += light; }
            sum += light * lit(p.position, f, d.xyz, 1e30, shadows);
        }
    }
    return sum;
}
fn limited(c: vec3f, bounce: u32) -> vec3f {
    let m = max(c.x, max(c.y, c.z));
    if bounce > 0u && u.clamp > 0.0 && m > u.clamp { return c * (u.clamp / m); }
    return c;
}
fn background(d: vec3f) -> vec4f {
    switch u.background {
        case 1u: { return vec4f(u.background_color, 1.0); }
        case 2u: { return vec4f(sky(d), 1.0); }
        case 3u: { return vec4f(panorama(d, u.blurred_offset), 1.0); }
        default: { return vec4f(0.0); }
    }
}

struct Exit { hit: Hit, left: vec3f };
fn is_of(hit: Hit, p: Point) -> bool {
    if hit.copy != p.copy { return false; }
    return hit.copy != 0u || triangles[hit.triangle].w == p.material;
}
fn nearest_of(origin: vec3f, direction: vec3f, end: f32, p: Point) -> Hit {
    var hit = nearest(origin, direction, 0.0, end);
    for (var i = 0u; i < 64u && hit.triangle != NONE && !is_of(hit, p); i++) {
        hit = nearest(origin, direction, beyond(hit.t), end);
    }
    return hit;
}
// A long walk leaves nothing of an even spread of samples, so plain random numbers do.
var<private> quick_state: u32;
fn quick2() -> vec2f {
    let a = hash(quick_state);
    quick_state = hash(a + 1u);
    return vec2f(f32(a >> 8u), f32(quick_state >> 8u)) / 16777216.0;
}
/// Follows light under the surface until it comes out of the same mesh.
fn walk(p: Point, normal: vec3f, face: vec3f, view: vec3f, b: Bsdf) -> Exit {
    let nothing = Exit(Hit(0.0, NONE, 0.0, 0.0, 0u), vec3f(0.0));
    let a = clamp(b.base, vec3f(0.0), vec3f(1.0));
    let s = 4.20863 * a - sqrt(9.59217 + a * (41.6808 + a * 17.7126)) + 4.09712;
    let albedo = clamp(1.0 - s * s, vec3f(1e-4), vec3f(0.999999));
    let density = 1.0 / max(materials[p.material].radius, vec3f(1e-6));
    let axes = basis(normal);
    let wo = vec3f(dot(view, axes.t), dot(view, axes.b), dot(view, normal));
    let h = visible_normal(wo, vec2f(b.alpha), random2());
    let eta = clamp(materials[p.material].ior, 1.01, 3.0);
    let c = dot(wo, h);
    let d = h * (c / eta - sqrt(max(1.0 - (1.0 - c * c) / (eta * eta), 0.0))) - wo / eta;
    var direction = axes.t * d.x + axes.b * d.y + normal * d.z;
    if dot(direction, face) >= 0.0 { return nothing; }
    var origin = offset_point(p.position, face, direction);
    var left = vec3f(1.0);
    quick_state = hash(hash(rng_pixel ^ rng_dimension) ^ rng_sample);
    for (var i = 0u; i < 256u; i++) {
        let weights = left * albedo;
        let chances = weights / max(weights.x + weights.y + weights.z, 1e-20);
        let r = quick2();
        let which = select(0u, 1u, r.x >= chances.x) + select(0u, 1u, r.x >= chances.x + chances.y);
        let step = -log(1.0 - r.y) / density[which];
        let hit = nearest_of(origin, direction, step, p);
        if hit.triangle != NONE {
            let through = exp(-density * hit.t);
            left *= through / max(dot(chances, through), 1e-20);
            return Exit(hit, left);
        }
        let through = exp(-density * step) * density;
        left *= albedo * through / max(dot(chances, through), 1e-20);
        let most = max(left.x, max(left.y, left.z));
        if most < 1.0 {
            if quick2().x >= most { break; }
            left /= most;
        }
        origin += direction * step;
        direction = cone(quick2(), 2.0);
    }
    return nothing;
}

// What the denoiser needs to know about the surface that a path shows.
var<private> guide_albedo: vec3f;
var<private> guide_normal: vec3f;

// The shadow that a path met: what it adds to the picture when no light is left, and the light on
// the catcher with and without what is in the way.
var<private> shade: vec4f;
var<private> caught: vec2f;
fn catch_shadow(hit: Hit, direction: vec3f) {
    let p = point_at(hit);
    var f: Frame;
    f.face = select(p.face, -p.face, dot(p.face, direction) > 0.0);
    is_paper = true;
    var shadowed = direct(p, f, true, true, 1.0);
    is_paper = false;
    if (u.flags & 2u) == 0u {
        let axes = basis(f.face);
        let d = cosine(random2());
        let toward = axes.t * d.x + axes.b * d.y + f.face * d.z;
        let light = sky(toward) * air_clearness(p.position, toward, 1e30);
        if any(light != vec3f(0.0)) {
            open_light += light;
            shadowed += light * visibility(offset_point(p.position, f.face, toward), toward, 1e30);
        }
    }
    caught = vec2f(dot(shadowed, vec3f(1.0)), dot(open_light, vec3f(1.0)));
}
fn fog_at(distance: f32) -> f32 {
    switch u.fog {
        case 1u: { return clamp((distance - u.fog_range.x) / max(u.fog_range.y - u.fog_range.x, 1e-6), 0.0, 1.0); }
        case 2u: { let x = u.fog_range.z * distance; return 1.0 - exp(-x * x); }
        default: { return 0.0; }
    }
}

// ---- light through glass and water, `caustics.rs`

const LISTS = 524288u;
fn photon_cell(p: vec3f) -> vec3i { return vec3i(floor(p / (2.0 * u.photon_radius))); }
fn photon_list(cell: vec3i) -> u32 {
    let c = bitcast<vec3u>(cell);
    return hash(c.x ^ hash(c.y ^ hash(c.z))) & (LISTS - 1u);
}
/// Follows a photon from a lamp through the glass to where it lands.
fn photon(index: u32) {
    rng_pixel = hash((0x5bd1e995u ^ u.round) ^ hash(u.run.z));
    rng_sample = index;
    rng_dimension = 0u;
    start_dice();
    let light = lights[min(u32(random() * f32(u.lights)), u.lights - 1u)];
    let r = random();
    var low = 0u; var high = u.casters - 1u;
    while low < high {
        let middle = (low + high) / 2u;
        if casters[middle].cumulative <= r { low = middle + 1u; } else { high = middle; }
    }
    let q = random2();
    let radius = sqrt(q.x);
    var p = point_at(Hit(0.0, casters[low].triangle, radius * (1.0 - q.y), radius * q.y, 0u));
    let lamp = view_lamp(light, p.position);
    let axes = basis(lamp.direction);
    let d = cone(random2(), lamp.height);
    let toward = axes.t * d.x + axes.b * d.y + lamp.direction * d.z;
    var flux = lamp.color * (abs(dot(toward, p.face)) * u.caster_area)
        * air_clearness(p.position, toward, lamp.distance);
    if max(flux.x, max(flux.y, flux.z)) <= 0.0 { return; }
    flux *= visibility(offset_point(p.position, p.face, toward), toward, lamp.distance);
    let bright = max(flux.x, max(flux.y, flux.z));
    if bright <= 0.0 { return; }
    var direction = -toward;
    var inside = vec3f(0.0);
    wave = 0.0;
    for (var step = 0u; step <= u.run.w; step++) {
        rng_dimension = (step + 1u) << 16u;
        let m = material_at(p);
        let entering = dot(p.face, direction) < 0.0;
        let face = select(-p.face, p.face, entering);
        var n = select(p.normal, -p.normal, dot(p.normal, face) < 0.0);
        if dot(n, -direction) <= 1e-3 { n = face; }
        let axes = basis(n);
        let wo = -vec3f(dot(direction, axes.t), dot(direction, axes.b), dot(direction, n));
        if wo.z <= 0.0 { return; }
        flux *= split(m);
        let b = surface(m, p, base_color(p).xyz, entering);
        let wi = choose(b, wo);
        let s = scatter(b, wo, wi);
        direction = axes.t * wi.x + axes.b * wi.y + n * wi.z;
        if s.density <= 0.0 || dot(direction, face) * wi.z <= 0.0 { return; }
        flux *= s.f / s.density;
        if wi.z < 0.0 { inside = select(vec3f(0.0), m.absorption.xyz, entering); }
        let left = max(flux.x, max(flux.y, flux.z)) / bright;
        if left < 0.1 {
            if random() >= left * 10.0 { return; }
            flux /= left * 10.0;
        }
        var origin = offset_point(p.position, face, direction);
        var landed = false;
        for (var passed = 0u; passed <= 64u; passed++) {
            let hit = nearest(origin, direction, 0.0, 1e30);
            if hit.triangle == NONE { return; }
            p = point_at(hit);
            flux *= exp(-inside * hit.t) * air_clearness(origin, direction, hit.t) * through_smoke(origin, direction, hit.t);
            let next = material_at(p);
            let base = base_color(p);
            var passes = (next.bits & ADDITIVE) != 0u;
            if !passes && (next.bits & BLENDED) != 0u { passes = random() >= base.w; }
            if !passes && (next.bits & THIN) != 0u {
                let part = pane(next, dot(p.face, direction));
                let chance = (part.x + part.y + part.z) / 3.0;
                if random() >= chance { return; }
                flux *= base.xyz * part / chance;
                passes = true;
            }
            if !passes { landed = true; break; }
            origin = offset_point(p.position, p.face, direction);
        }
        if !landed { return; }
        let ground = materials[p.material];
        if (ground.bits & LENS) != 0u { continue; }
        if ground.shading != 0u || !is_finite(vec4f(flux, 0.0)) { return; }
        let front = dot(p.face, direction) < 0.0;
        let list = photon_list(photon_cell(p.position));
        photons[index] = Photon(p.position, atomicExchange(&photon_lists[list], index + 1u), flux, 0.0,
            -direction, 0.0, select(-p.face, p.face, front), 0.0);
        return;
    }
}
@compute @workgroup_size(64)
fn shine(@builtin(global_invocation_id) id: vec3u) { photon(id.x); }

/// The light of the photons around a point.
fn gather(p: Point, f: Frame) -> vec3f {
    let r = u.photon_radius;
    let low = photon_cell(p.position - r);
    var sum = vec3f(0.0);
    for (var i = 0u; i < 8u; i++) {
        let cell = low + vec3i(vec3u(i, i >> 1u, i >> 2u) & vec3u(1u));
        // 0 is the end of a list.
        var index = atomicLoad(&photon_lists[photon_list(cell)]);
        for (var k = 0u; k < 4096u && index != 0u; k++) {
            let photon = photons[index - 1u];
            index = photon.next;
            if any(photon_cell(photon.position) != cell) { continue; }
            let to = photon.position - p.position;
            let near = 1.0 - dot(to, to) / (r * r);
            if near <= 0.0 || dot(photon.face, f.face) < 0.7 || abs(dot(to, f.face)) > r * 0.5 { continue; }
            let c = dot(photon.from_, f.n);
            if c > 1e-3 { sum += scatter_world(f, photon.from_).f * photon.light * (near / max(c, 0.05)); }
        }
    }
    return sum * (2.0 / (PI * r * r));
}

/// The axes along the surface. Highlights on brushed metal are long along the first one.
fn marked(m: Material, p: Point, n: vec3f) -> Basis {
    let plain = basis(n);
    if !EFFECTS || m.marks.x <= 0.0 { return plain; }
    var along = safe_normal(p.along - n * dot(n, p.along));
    if dot(along, along) < 0.5 { along = plain.t; }
    let t = along * cos(m.marks.y) + cross(n, along) * sin(m.marks.y);
    return Basis(t, cross(n, t));
}
fn unit(c: vec3f) -> vec3f { return clamp(c, vec3f(0.0), vec3f(1.0)); }

fn radiance(ray_origin: vec3f, ray_direction: vec3f, ray_end: f32) -> vec4f {
    var origin = ray_origin; var direction = ray_direction; var end = ray_end;
    var light = vec3f(0.0); var throughput = vec3f(1.0); var coverage = 0.0;
    var density = CERTAIN; var env_intensity = 1.0;
    var bounce = 0u; var passed = 0u; var fresh = true;
    var quiet = false; var through = false;
    // The glass or water around the ray: what it takes away, and the scale of photons in it.
    var inside = u.around;
    let has_photons = EFFECTS && u.casters > 0u;
    var guided = false; var mirrors = vec3f(1.0);
    guide_albedo = vec3f(0.0); guide_normal = vec3f(0.0);
    var open = 1.0; var travelled = 0.0; var start = origin;
    var before = vec4f(0.0); var catch_opacity = -1.0;
    wave = 0.0; start_dice();
    var drift = 0u;
    is_paper = false; is_air = false; is_hair = false; is_drawn = false; ghost = false; shade = vec4f(0.0); caught = vec2f(0.0);
    loop {
        if fresh { fresh = false; rng_dimension = (bounce + 1u) << 16u; }
        let camera_ray = bounce == 0u;
        let hit = find(origin, direction, end, camera_ray);
        let was_ghost = ghost; ghost = false;
        var catcher = Hit(hit.t, NONE, 0.0, 0.0, 0u);
        if EFFECTS && camera_ray && catch_opacity < 0.0 && u.solid != NONE {
            catcher = find_catcher(origin, direction, hit.t);
        }
        // Light in the air before the surface, and where the path meets something there.
        var before_end = catcher.t; var is_met = false;
        var medium = vec3f(0.0); var in_smoke = false; var ahead = 0.0;
        if EFFECTS && u.volumes > 0u {
            for (var i = 0u; i < u.volumes; i++) {
                let way = meet_smoke(i, origin, direction, before_end, random());
                if way < before_end {
                    before_end = way; is_met = true; in_smoke = true;
                    medium = volumes[i].color; ahead = volumes[i].forward;
                }
            }
            for (var i = 0u; i < u.volumes; i++) {
                if volumes[i].burns != 0u {
                    light += limited(throughput * fire_glow(i, origin, direction, before_end), bounce);
                }
            }
        }
        if EFFECTS && u.air_density > 0.0 {
            forward = u.air_forward;
            let part = air_inside(origin, direction, before_end);
            if part.y > part.x {
                let place = air_sample(origin, direction, part, random2());
                var there: Point; var f: Frame;
                there.position = origin + direction * place.x;
                f.face = vec3f(0.0); f.wo = direction;
                is_air = true;
                let found = direct(there, f, true, true, 1.0);
                is_air = false;
                let share = u.air_density * exp(-u.air_density * (place.x - part.x)) / place.y;
                light += limited(throughput * u.air_color * found * share, bounce);
                let way = part.x - log(1.0 - random()) / u.air_density;
                if way < part.y {
                    is_met = true; before_end = way; in_smoke = false;
                    medium = u.air_color; ahead = u.air_forward;
                }
            }
        }
        if EFFECTS && u.particles > 0u {
            let h = haze(origin, direction, before_end, travelled, density);
            light += limited(throughput * h.xyz, bounce);
            throughput *= h.w;
            if camera_ray { coverage += open * (1.0 - h.w); open *= h.w; }
        }
        if EFFECTS && is_met {
            if !camera_ray && !(quiet && through) {
                light += limited(throughput * met_lamps(start, direction, travelled, before_end, density), bounce);
            }
            if !guided { guided = true; guide_albedo = mirrors * unit(medium); }
            if camera_ray { coverage += open; }
            throughput *= medium;
            forward = ahead;
            if in_smoke {
                var there: Point; var f: Frame;
                there.position = origin + direction * before_end;
                f.face = vec3f(0.0); f.wo = direction;
                is_air = true;
                light += limited(throughput * direct(there, f, true, true, 1.0), bounce);
                is_air = false;
                drift = min(drift + 1u, 64u);
            }
            if bounce >= u.run.w + drift { break; }
            let next = air_turn(direction, random2());
            density = air_phase(dot(direction, next));
            env_intensity = 1.0;
            bounce++;
            quiet = false; through = false;
            if bounce > 2u {
                let survival = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
                if random() >= survival { break; }
                throughput /= survival;
            }
            origin += direction * before_end;
            direction = next;
            end = 1e30;
            travelled = 0.0; start = origin; fresh = true;
            continue;
        }
        if EFFECTS && catcher.triangle != NONE {
            before = vec4f(light, coverage);
            catch_shadow(catcher, direction);
            let p = point_at(catcher);
            catch_opacity = clamp(materials[p.material].color.w, 0.0, 1.0);
            origin = offset_point(p.position, p.face, direction);
            end -= catcher.t;
            travelled += catcher.t;
            passed++;
            continue;
        }
        if !camera_ray && !(quiet && through) {
            light += limited(throughput * met_lamps(start, direction, travelled, hit.t, density), bounce);
        }
        if hit.triangle == NONE {
            if !guided {
                if camera_ray { guide_albedo = unit(background(direction).xyz); }
                else { guide_albedo = mirrors * unit(sky(direction)); }
            }
            if camera_ray {
                let b = background(direction);
                light += throughput * b.xyz; coverage += open * b.w;
            } else {
                let weight = mis(density, sky_density(direction));
                light += limited(throughput * sky(direction) * (env_intensity * weight), bounce);
            }
            break;
        }
        var p = point_at(hit);
        let m = material_at(p);
        let base = base_color(p);
        let entering = dot(p.face, direction) < 0.0;
        let is_pane = (m.bits & THIN) != 0u;
        if !entering && m.transmission > 0.0 && !is_pane {
            throughput *= exp(-m.absorption.xyz * hit.t);
        } else {
            throughput *= exp(-inside.xyz * hit.t);
        }
        let glow = emitted(p, base.xyz, direction);
        let far = travelled + hit.t;
        var fog = 0.0;
        if EFFECTS && camera_ray && (m.bits & FOG) != 0u { fog = fog_at(distance(p.position, u.origin)); }
        if any(glow != vec3f(0.0)) {
            var other = 0.0;
            let index = emitter_of[hit.triangle];
            if index != NONE {
                let e = emitters[index];
                other = e.probability / e.area * far * far / max(abs(dot(p.face, direction)), 1e-6);
            }
            light += limited(throughput * glow * (base.w * (1.0 - fog) * mis(density, other)), bounce);
        }
        var passes = (m.bits & ADDITIVE) != 0u;
        if !passes && (m.bits & BLENDED) != 0u { passes = random() >= base.w; }
        if !passes && is_pane {
            let part = pane(m, dot(p.face, direction));
            let chance = (part.x + part.y + part.z) / 3.0;
            passes = random() < chance;
            if passes { throughput *= base.xyz * part / chance; }
            else if EFFECTS && m.marks.z > 0.0 { throughput *= (1.0 - part) / (1.0 - chance); }
        }
        if passes && passed < 64u {
            passed++;
            ghost = was_ghost;
            origin = offset_point(p.position, p.face, direction);
            end -= hit.t;
            travelled = far;
            continue;
        }
        if camera_ray { coverage += open; }
        let mist = u.fog_color * fog;
        if fog > 0.0 { light += throughput * mist; throughput *= 1.0 - fog; }
        if m.shading != 0u {
            if !guided { guide_albedo = mirrors * unit((base.xyz + glow) * (1.0 - fog) + mist); }
            if m.shading == 2u { light += throughput * (p.normal * 0.5 + 0.5); }
            break;
        }
        var f: Frame;
        let view = -direction;
        f.face = select(p.face, -p.face, dot(p.face, view) < 0.0);
        f.n = select(p.normal, -p.normal, dot(p.normal, f.face) < 0.0);
        if dot(f.n, view) <= 1e-3 { f.n = f.face; }
        throughput *= split(m);
        f.bsdf = surface(m, p, base.xyz, entering);
        if !guided {
            mirrors *= unit((f.bsdf.base + glow) * (1.0 - fog) + mist);
            guide_albedo = mirrors; guide_normal = f.n;
            guided = max(f.bsdf.metalness, f.bsdf.transmission) <= 0.9 || f.bsdf.alpha >= 0.01;
        }
        if EFFECTS && (m.bits & TOON) != 0u {
            // As in `mod.rs`.
            let toon = toons[p.material];
            let shadows = (m.bits & RECEIVES) != 0u;
            let ink = (m.bits & INK) != 0u;
            if ink {
                f.n = p.normal;
                light += limited(throughput * toon.ink * (1.0 - toon.ink_lighting), bounce);
                throughput *= toon.ink * toon.ink_lighting;
            }
            var shade_color = toon.shade;
            if toon.maps.x != NONE { shade_color *= sample_map(toon.maps.x, p.uv).xyz; }
            var shift = toon.shift;
            if toon.maps.y != NONE { shift += sample_map(toon.maps.y, p.uv).x * toon.shift_scale; }
            var rim = toon.rim * pow(clamp(1.0 - dot(f.n, view) + toon.rim_lift, 0.0, 1.0), max(toon.rim_power, 1e-5));
            if toon.maps.z != NONE {
                var x = vec3f(view.z, 0.0, -view.x);
                x = select(vec3f(1.0, 0.0, 0.0), normalize(x), dot(x, x) > 1e-20);
                let y = cross(view, x);
                rim += toon.matcap * sample_map(toon.maps.z, vec2f(dot(x, f.n), -dot(y, f.n)) * 0.495 + 0.5).xyz;
            }
            if toon.maps.w != NONE { rim *= sample_map(toon.maps.w, p.uv).xyz; }
            let sheen = rim * toon.rim_lighting;
            let half = max(1.0 - toon.hardness, 1e-3);
            var lamps = vec3f(0.0); var all_light = vec3f(0.0);
            let lift = lifted(hit, p, f.face);
            for (var i = 0u; i < u.lights; i++) {
                let lamp = view_lamp(lights[i], p.position);
                let axes = basis(lamp.direction);
                let d = cone(random2(), lamp.height);
                if all(lamp.color == vec3f(0.0)) { continue; }
                let toward = axes.t * d.x + axes.b * d.y + lamp.direction * d.z;
                let bright = clamp((dot(toward, f.n) + shift + half) / (2.0 * half), 0.0, 1.0);
                var near = vec3f(1.0); var far = vec3f(1.0);
                if shadows {
                    let from_ = offset_point(lift, f.face, toward);
                    let front = dot(toward, f.face) > 0.0;
                    if !ink && bright > 0.0 && front { near = visibility(from_, toward, lamp.distance); }
                    far = near;
                    if ink || !front || any(near != vec3f(1.0)) {
                        ghost = true;
                        far = visibility(from_, toward, lamp.distance);
                        ghost = false;
                    }
                }
                let c = lamp.color * far * (air_clearness(p.position, toward, lamp.distance) / PI);
                lamps += c * (shade_color + (base.xyz - shade_color) * near * bright);
                all_light += c;
            }
            is_drawn = true; ghost = true; evenness = toon.evenness;
            let rest = direct(p, f, shadows, false, m.env_intensity);
            ghost = false;
            let color = base.xyz + sheen;
            light += limited(throughput * (lamps + rim * (1.0 - toon.rim_lighting) + sheen * all_light + color * rest), bounce);
            let which = random(); let r = random2();
            var next: vec3f;
            if which < evenness {
                let z = 1.0 - 2.0 * r.x;
                let across = sqrt(max(1.0 - z * z, 0.0));
                next = vec3f(across * cos(TAU * r.y), across * sin(TAU * r.y), z);
            } else {
                let axes = basis(f.n);
                let d = cosine(r);
                next = axes.t * d.x + axes.b * d.y + f.n * d.z;
            }
            density = scatter_world(f, next).density;
            is_drawn = false;
            if bounce >= u.run.w + drift { break; }
            throughput *= select(min(color, vec3f(0.95)), color, bounce == 0u);
            env_intensity = m.env_intensity;
            bounce++;
            quiet = true; through = true; guided = true; ghost = true;
            if bounce > 2u {
                let survival = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
                if random() >= survival { break; }
                throughput /= survival;
            }
            origin = offset_point(p.position, f.face, next);
            direction = next;
            end = 1e30;
            travelled = 0.0; start = origin; fresh = true;
            continue;
        }
        if EFFECTS && (m.bits & HAIR) != 0u {
            make_hair(p.along, view, random() * 2.0 - 1.0, base.xyz, m.roughness);
            hair_width = p.width;
            is_hair = true;
            light += limited(throughput * direct(p, f, (m.bits & RECEIVES) != 0u, true, m.env_intensity), bounce);
            quiet = false; through = false; guided = true;
            let which = random(); let r = random2();
            let next = choose_hair(which, r, random());
            let s = scatter_hair(next);
            let behind = leave(p.position, f.face, next);
            is_hair = false;
            if bounce >= u.run.w + drift || !(s.density > 0.0 && s.density < 1e30) { break; }
            throughput *= s.f / s.density;
            density = s.density;
            env_intensity = m.env_intensity;
            bounce++;
            if bounce > 2u {
                let survival = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
                if random() >= survival { break; }
                throughput /= survival;
            }
            origin = behind;
            direction = next;
            end = 1e30;
            travelled = 0.0; start = origin; fresh = true;
            continue;
        }
        var toward = view;
        let below = light_below(f.bsdf, dot(view, f.n));
        if below.y > 0.0 {
            if random() < below.y {
                let exit = walk(p, f.n, f.face, view, f.bsdf);
                if exit.hit.triangle == NONE { break; }
                throughput *= exit.left * (below.x / below.y);
                p = point_at(exit.hit);
                f.face = select(-p.face, p.face, entering);
                f.n = f.face;
                toward = f.face;
                f.bsdf = exit_bsdf();
            } else {
                throughput /= 1.0 - below.y;
            }
        }
        let axes = marked(m, p, f.n);
        f.t = axes.t; f.b = axes.b;
        f.wo = to_local(f, toward);
        let casts = has_photons && (m.bits & LENS) != 0u;
        light += limited(throughput * direct(p, f, (m.bits & RECEIVES) != 0u, !(casts && quiet), m.env_intensity), bounce);
        if casts {
            through = true;
        } else {
            quiet = has_photons && (f.bsdf.metalness < 0.5 || f.bsdf.alpha > 0.1);
            through = false;
            if quiet { light += limited(throughput * gather(p, f) * inside.w, bounce); }
        }
        if bounce >= u.run.w + drift || f.wo.z <= 0.0 { break; }

        let wi = choose(f.bsdf, f.wo);
        let s = scatter(f.bsdf, f.wo, wi);
        let next = f.t * wi.x + f.b * wi.y + f.n * wi.z;
        if s.density <= 0.0 || dot(next, f.face) * wi.z <= 0.0 { break; }
        throughput *= s.f / s.density;
        density = s.density;
        if wi.z < 0.0 && m.transmission > 0.0 && !is_pane {
            let ior = clamp(m.ior, 1.01, 3.0);
            inside = select(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(m.absorption.xyz, 1.0 / (ior * ior)), entering);
        }
        env_intensity = m.env_intensity;
        bounce++;
        if bounce > 2u {
            let survival = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
            if random() >= survival { break; }
            throughput /= survival;
        }
        origin = offset_point(p.position, f.face, next);
        direction = next;
        end = 1e30;
        travelled = 0.0; start = origin; fresh = true;
    }
    if EFFECTS && catch_opacity >= 0.0 {
        let under = vec4f(light, coverage) - before;
        shade = vec4f(-under.xyz, 1.0 - before.w - under.w) * catch_opacity;
        if !is_finite(shade) { shade = vec4f(0.0); caught = vec2f(0.0); }
    }
    return vec4f(light, coverage);
}

// Metal may assume that no number is infinite, so the bits have to tell.
fn is_finite(v: vec4f) -> bool {
    return all((bitcast<vec4u>(v) & vec4u(0x7f800000u)) != vec4u(0x7f800000u));
}

/// Looks at the grain of a block, `is_noisy` in `mod.rs`.
@compute @workgroup_size(8, 8)
fn judge(@builtin(global_invocation_id) id: vec3u) {
    let columns = (u.size.x + 7u) / 8u;
    if id.x >= columns || id.y >= (u.size.y + 7u) / 8u { return; }
    var error = 0.0; var brightness = 0.0; var count = 0.0;
    for (var y = id.y * 8u; y < min(id.y * 8u + 8u, u.size.y); y++) {
        for (var x = id.x * 8u; x < min(id.x * 8u + 8u, u.size.x); x++) {
            let at = (y * u.size.x + x) * u.stride;
            let n = max(output[at + 1u].w, 2.0);
            let mean = dot(output[at].xyz, vec3f(1.0)) / (3.0 * n);
            error += max(output[at + 2u].w / n - mean * mean, 0.0) / (n - 1.0);
            brightness += max(mean, 0.0);
            count += 1.0;
        }
    }
    clean[id.y * columns + id.x] = select(1u, 0u, error > u.noise * u.noise * (brightness + 0.01 * count));
}
/// Whether the block of a pixel and all beside it are clean.
fn is_done(pixel: vec2u) -> bool {
    if u.noise <= 0.0 { return false; }
    let size = vec2i((u.size + 7u) / 8u);
    let at = vec2i(pixel / 8u);
    for (var i = 0; i < 9; i++) {
        let near = at + vec2i(i % 3, i / 3) - 1;
        if all(near >= vec2i(0)) && all(near < size) && clean[near.y * size.x + near.x] == 0u { return false; }
    }
    return true;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.size.x || id.y >= u.size.y { return; }
    if is_done(id.xy) { return; }
    let index = id.y * u.size.x + id.x;
    let done = u32(output[index * u.stride + 1u].w);
    var squares = 0.0;
    var sum = vec4f(0.0); var albedo_sum = vec3f(0.0); var normal_sum = vec3f(0.0);
    var shade_sum = vec4f(0.0); var caught_sum = vec2f(0.0);
    for (var i = 0u; i < u.run.y; i++) {
        rng_pixel = hash(index ^ hash(u.run.z));
        rng_sample = done + i;
        rng_dimension = 0u;
        let pixel = vec2f(id.xy) + random2();
        let p = pixel / vec2f(u.size) * 2.0 - 1.0 - vec2f(u.shift.x, -u.shift.y);
        let across = u.right * p.x - u.up * p.y;
        var origin = u.origin;
        var direction = u.forward + across;
        if (u.flags & 1u) != 0u {
            origin += across;
            direction = u.forward;
        } else if u.aperture > 0.0 {
            let angle = random() * TAU;
            let radius = sqrt(random()) * u.aperture;
            let on_lens = (normalize(u.right) * cos(angle) + normalize(u.up) * sin(angle)) * radius;
            origin += on_lens;
            direction = direction * u.focus - on_lens;
        }
        let stretch = length(direction) / dot(direction, u.forward);
        direction = normalize(direction);
        let light = radiance(origin + direction * (u.near * stretch), direction, (u.far - u.near) * stretch);
        if is_finite(light) {
            sum += light;
            let bright = dot(light.xyz, vec3f(1.0)) / 3.0;
            squares += bright * bright;
        }
        albedo_sum += guide_albedo; normal_sum += guide_normal;
        if EFFECTS { shade_sum += shade; caught_sum += caught; }
    }
    let at = index * u.stride;
    output[at] += sum;
    output[at + 1u] += vec4f(albedo_sum, f32(u.run.y));
    output[at + 2u] += vec4f(normal_sum, squares);
    if u.stride > 4u {
        output[at + 4u] += shade_sum;
        output[at + 5u] += vec4f(caught_sum, 0.0, 0.0);
    }
    if u.run.x == u.first {
        let p = (vec2f(id.xy) + 0.5) / vec2f(u.size) * 2.0 - 1.0 - vec2f(u.shift.x, -u.shift.y);
        let across = u.right * p.x - u.up * p.y;
        let straight = (u.flags & 1u) != 0u;
        let origin = select(u.origin, u.origin + across, straight);
        let toward = select(u.forward + across, u.forward, straight);
        let stretch = length(toward) / dot(toward, u.forward);
        let direction = normalize(toward);
        let eye = origin + direction * (u.near * stretch);
        var hit = find(eye, direction, (u.far - u.near) * stretch, true);
        if EFFECTS && u.solid != NONE {
            let catcher = find_catcher(eye, direction, hit.t);
            if catcher.triangle != NONE { hit = catcher; }
        }
        if EFFECTS && hit.copy != 0u {
            let copy = copies[hit.copy - 1u];
            hit.triangle = min(copy.start + hit.triangle - copy.first, 0x3ffffffeu);
        }
        output[at + 3u] = vec4f(bitcast<f32>(hit.triangle & 0x3fffffffu), hit.w1, hit.w2,
            select(hit.t, -1.0, hit.triangle == NONE));
    }
}
