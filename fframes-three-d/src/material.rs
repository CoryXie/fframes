use std::sync::Arc;

use glam::{Vec2, Vec3};

use crate::{Pattern, Rgb, Texture};

/// The side of a triangle that the renderer draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Side {
    /// The side where the vertices go counterclockwise. The default.
    #[default]
    Front,
    /// The other side.
    Back,
    /// Both sides.
    Double,
}

/// How a transparent surface or a particle combines with the color behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Blending {
    /// Alpha blending. The default.
    #[default]
    Normal,
    /// Adds light, for glows, energy, sparks and holograms. It never makes a color darker.
    Additive,
}

/// The lighting model of a [`Material`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Shading {
    /// Physically based metal and roughness, three.js `MeshStandardMaterial`. With
    /// clearcoat it is `MeshPhysicalMaterial`. The default.
    #[default]
    Standard,
    /// No lighting, three.js `MeshBasicMaterial`. The surface shows its color and its
    /// emissive light.
    Unlit,
    /// Invisible except for the shadows that fall on it, three.js `ShadowMaterial`. Put it
    /// on a floor to ground objects over an SVG background.
    ShadowCatcher,
    /// World space normals as colors, for debugging.
    Normals,
}

/// A number of a [`Material`] that a [`ValueMap`] changes from place to place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialValue {
    /// [`Material::roughness`]
    Roughness,
    /// [`Material::metalness`]
    Metalness,
    /// [`Material::specular`]
    Specular,
    /// [`Material::transmission`]
    Transmission,
    /// [`Material::subsurface`]
    Subsurface,
    /// [`Material::sheen`]
    Sheen,
    /// [`Material::sheen_roughness`]
    SheenRoughness,
    /// [`Material::clearcoat`]
    Clearcoat,
    /// [`Material::clearcoat_roughness`]
    ClearcoatRoughness,
    /// [`Material::anisotropy`]
    Anisotropy,
    /// [`Material::film_thickness`]
    FilmThickness,
}

/// One of the four numbers of a texel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextureChannel {
    /// The first one, the right one for gray images. The default.
    #[default]
    Red,
    Green,
    Blue,
    Alpha,
}

/// A texture that multiplies a number of a [`Material`]. Only path tracing reads it.
#[derive(Debug, Clone)]
pub struct ValueMap {
    pub value: MaterialValue,
    /// Load it with [`Texture::decode_linear`].
    pub texture: Arc<Texture>,
    pub channel: TextureChannel,
    /// What a black texel multiplies with. White ones leave the number as it is. Default 0.
    pub low: f32,
}

/// Lines that an expression makes in a face: on the forehead with raised brows, beside the eyes with
/// a smile. A height map that is as deep as the shape of the mesh is strong.
#[derive(Debug, Clone)]
pub struct Wrinkles {
    /// Heights as in [`Material::bump_map`].
    pub map: Arc<Texture>,
    /// How much higher white is than black in meters, at the full shape. About 0.0005 for a face.
    pub height: f32,
    /// The index of the morph target whose weight makes the lines deep, see
    /// [`Geometry::morph_index`](crate::Geometry::morph_index). `None` is always there, for pores.
    pub shape: Option<usize>,
}

/// The look of a surface, after three.js `MeshStandardMaterial`.
///
/// A material is a plain value, and each mesh owns its copy. To animate a property, set it
/// on the scene of the frame: `scene[id].material_mut().unwrap().emissive_intensity = glow`.
///
/// ```rust
/// use fframes::three_d::{Material, Rgb};
///
/// let steel = Material::metal(0xb8c0cc, 0.3);
/// let paint = Material::standard(0xff5500).roughness(0.45).clearcoat(1.0);
/// let visor = Material::standard(0x111111).emissive(0x33ddff, 6.0);
/// let ghost = Material::standard(0x88ccff).opacity(0.3).additive();
/// ```
#[derive(Debug, Clone)]
pub struct Material {
    /// Default [`Shading::Standard`].
    pub shading: Shading,
    /// The base color. Default white.
    pub color: Rgb,
    /// `0..1`, default 1. Below 1, or with [`Material::transparent`], the renderer blends
    /// the surface after the opaque geometry, sorted back to front. Otherwise the surface
    /// is opaque and the alpha of `map` and of vertex colors has no effect.
    pub opacity: f32,
    /// `0..1`, default 0.
    pub metalness: f32,
    /// `0..1`, default 1. [`Material::standard`] sets 0.5.
    pub roughness: f32,
    /// The color of the emitted light. Default black.
    pub emissive: Rgb,
    /// The multiplier for `emissive`. Default 1.
    pub emissive_intensity: f32,
    /// A second glossy layer on top, as on car paint, `0..1`. Default 0.
    pub clearcoat: f32,
    /// The roughness of the clearcoat. Default 0.05.
    pub clearcoat_roughness: f32,
    /// How strong the mirror layer of plastic, paint or skin is, `0..1`. 0 is perfectly matte.
    /// Metals do not use it. Default 1. Only path tracing reads it.
    pub specular: f32,
    /// How much light goes through the surface as through glass, `0..1`. Default 0. Metals do
    /// not let light through. The mesh has to be closed, because light bends when it enters
    /// and when it leaves. Only path tracing reads this and the next four values, the default
    /// renderer shows glass as a solid surface.
    pub transmission: f32,
    /// How much light bends and how strongly the surface mirrors: 1.33 for water, 1.5 for glass
    /// and plastic, 2.4 for diamond. Default 1.5.
    pub ior: f32,
    /// The color that white light has after `attenuation_distance` meters inside. Default
    /// white. Thick glass gets darker than thin glass, as in a wine bottle.
    pub attenuation_color: Rgb,
    /// Default infinite, which leaves the light as it is.
    pub attenuation_distance: f32,
    /// A pane without an inside, for windows and soap bubbles that are modeled as one surface.
    /// Light goes straight through, and lamps shine through it. Default `false`.
    pub thin: bool,
    /// How much of the matte light goes under the surface and comes out nearby, `0..1`, as in
    /// skin, wax, milk and marble. Default 0. The mesh has to be closed. Only path tracing
    /// reads it.
    pub subsurface: f32,
    /// How far red, green and blue light go under the surface before they turn, in meters. The
    /// default is that of human skin (Jensen 2001). It means the same as `Subsurface Radius`
    /// times `Scale` in Blender.
    pub subsurface_radius: Vec3,
    /// The soft shine of fibers at the edges of cloth, velvet and peaches, `0..1`. Default 0.
    /// Only path tracing reads it.
    pub sheen: f32,
    /// Default white.
    pub sheen_color: Rgb,
    /// 0.3 for silk velvet to 0.8 for wool. Default 0.5.
    pub sheen_roughness: f32,
    /// How much longer the highlights are in one direction than in the other, `0..1`, as on
    /// brushed metal, satin and records. They are long along `+U` of the texture coordinates,
    /// which is across the marks of the brush. Default 0. It means the same as `Anisotropic` in
    /// Blender. Only path tracing reads it.
    pub anisotropy: f32,
    /// Turns the long direction counterclockwise from `+U`, in radians. Default 0.
    pub anisotropy_rotation: f32,
    /// The thickness of a clear film on the surface in nanometers, 0 for none. 100 to 1000 give
    /// the colors of soap bubbles, oil on water, beetles and hot steel. Default 0. On a `thin`
    /// surface that lets all light through it is the only thing there, as in a bubble. Only path
    /// tracing reads it.
    pub film_thickness: f32,
    /// The refractive index of the film: 1.33 for water and soap, 1.5 for oil, 2 for oxides.
    /// Default 1.33.
    pub film_ior: f32,
    /// How much more glass bends blue light than red light, which makes rainbows: 0.31 for
    /// window glass, 0.36 for diamond, 0.6 for lead crystal, and more for show. It is 20 divided
    /// by the Abbe number, as in glTF. Default 0. Only path tracing reads it.
    pub dispersion: f32,
    /// Light on it as on a hair, for the meshes of [`Geometry::fur`](crate::Geometry::fur) and
    /// [`Geometry::strands`](crate::Geometry::strands). `color` is that of much hair together.
    /// Default `false`. Only path tracing shows it.
    pub hair: bool,
    /// Light on it as in a drawing, see [`Toon`]. Default `None`.
    pub toon: Option<Toon>,
    /// What it is made of, see [`Material::pattern`]. Default `None`.
    pub pattern: Option<Pattern>,
    /// Blended surfaces with a higher number are drawn later, whatever their distance is. Path
    /// tracing does not need it. Default 0.
    pub order: i32,
    /// How much of the [`Reflector`](crate::Reflector) of the scene the surface shows instead
    /// of the environment reflection, `0..1`. Default 0. Roughness blurs it. Only surfaces on
    /// the plane of the reflector can use it.
    pub reflection: f32,
    /// The multiplier for the reflections and the ambient light of the environment.
    /// Default 1.
    pub env_intensity: f32,
    /// Shading with the face normal of each triangle, for a faceted look. Default `false`.
    pub flat_shading: bool,
    /// Default [`Side::Front`].
    pub side: Side,
    /// Default [`Blending::Normal`].
    pub blending: Blending,
    /// Blending also at opacity 1. Default `false`.
    pub transparent: bool,
    /// Blended surfaces write depth only when this is set. Default `false`.
    pub depth_write: bool,
    /// The base color texture, three.js `map`. It multiplies `color`.
    pub map: Option<Arc<Texture>>,
    /// The emissive texture, three.js `emissiveMap`. It multiplies `emissive`.
    pub emissive_map: Option<Arc<Texture>>,
    /// The glTF metallic-roughness texture: roughness in green, metalness in blue.
    pub metal_rough_map: Option<Arc<Texture>>,
    /// The tangent space normal map, three.js `normalMap`. Green points up in the image (the
    /// OpenGL convention of three.js and glTF). Load it with [`Texture::decode_linear`].
    pub normal_map: Option<Arc<Texture>>,
    /// How much the normal map bends the normals, three.js `normalScale`. Default 1.
    pub normal_scale: f32,
    /// A height map, three.js `bumpMap`: scratches, pores and embossed letters. It only bends the
    /// light. [`Geometry::displace`](crate::Geometry::displace) changes the shape. Its red channel
    /// is the height. Load it with [`Texture::decode_heights`] or make it with
    /// [`Texture::from_values`]. Only path tracing reads it.
    pub bump_map: Option<Arc<Texture>>,
    /// How much higher white is than black in the bump map, in meters. Default 0.01.
    pub bump_height: f32,
    /// More height maps, on top of `bump_map`. Only path tracing reads them.
    pub wrinkles: Vec<Wrinkles>,
    /// Textures for single numbers of the material. Only path tracing reads them.
    pub value_maps: Vec<ValueMap>,
    /// The ambient occlusion map, three.js `aoMap`. Its red channel darkens the light from
    /// the environment and the ambient lights. Load it with [`Texture::decode_linear`].
    pub ao_map: Option<Arc<Texture>>,
    /// Whether the scene fog applies. Default `true`.
    pub fog: bool,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            shading: Shading::Standard,
            color: Rgb::WHITE,
            opacity: 1.0,
            metalness: 0.0,
            roughness: 1.0,
            emissive: Rgb::BLACK,
            emissive_intensity: 1.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.05,
            specular: 1.0,
            transmission: 0.0,
            ior: 1.5,
            attenuation_color: Rgb::WHITE,
            attenuation_distance: f32::INFINITY,
            thin: false,
            subsurface: 0.0,
            subsurface_radius: Vec3::new(0.0037, 0.0014, 0.0007),
            sheen: 0.0,
            sheen_color: Rgb::WHITE,
            sheen_roughness: 0.5,
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            film_thickness: 0.0,
            film_ior: 1.33,
            dispersion: 0.0,
            hair: false,
            toon: None,
            pattern: None,
            order: 0,
            reflection: 0.0,
            env_intensity: 1.0,
            flat_shading: false,
            side: Side::Front,
            blending: Blending::Normal,
            transparent: false,
            depth_write: false,
            map: None,
            emissive_map: None,
            metal_rough_map: None,
            normal_map: None,
            normal_scale: 1.0,
            bump_map: None,
            bump_height: 0.01,
            wrinkles: Vec::new(),
            value_maps: Vec::new(),
            ao_map: None,
            fog: true,
        }
    }
}

/// The light on anime characters, as VRM models have it (`MToon`): one color in the light and one in
/// the shade, with an edge between them. The color of the material is that in the light. Shadows
/// fall on it as shade. Vertex colors only change the color in the light.
#[derive(Debug, Clone)]
pub struct Toon {
    /// The color in the shade. Skin has a warm one. Default black.
    pub shade: Rgb,
    /// It multiplies `shade`. It is often the same as the color map.
    pub shade_map: Option<Arc<Texture>>,
    /// Where the edge is, `-1..1`. 0 is where the light only just touches the surface, and higher
    /// values make the lit part larger. Default 0.
    pub shift: f32,
    /// Its red channel times `shift_scale` adds to `shift`. Load it with
    /// [`Texture::decode_linear`].
    pub shift_map: Option<Arc<Texture>>,
    pub shift_scale: f32,
    /// How sharp the edge is: 1 is a hard line, and 0 is as soft as on a ball. Default 0.9.
    pub hardness: f32,
    /// How much the light of the sky and of the surroundings is the same on all sides, `0..1`.
    /// Default 0.9.
    pub evenness: f32,
    /// A picture of a ball in some light. Each place shows the part of it that faces the same way,
    /// for shiny hair and metal.
    pub matcap: Option<Arc<Texture>>,
    /// It multiplies `matcap`. Default white.
    pub matcap_color: Rgb,
    /// Light that glows along the outline, as from a lamp behind. Default black.
    pub rim: Rgb,
    /// How thin the rim is: 2 is wide, and 5 is a thin line. Default 5.
    pub rim_power: f32,
    /// Moves the rim inwards. Default 0.
    pub rim_lift: f32,
    /// It multiplies the rim and the matcap.
    pub rim_map: Option<Arc<Texture>>,
    /// How much the rim and the matcap need light, `0..1`. At 0 they glow by themselves. Default 1.
    pub rim_lighting: f32,
    /// The line around the shape. Default `None`.
    pub outline: Option<Outline>,
    /// How far the textures move in a second, as a part of their size.
    pub scroll: Vec2,
    /// How far the textures turn around their middle in a second, in radians.
    pub spin: f32,
    /// Its blue channel multiplies `scroll` and `spin`. Load it with [`Texture::decode_linear`].
    pub motion_map: Option<Arc<Texture>>,
    /// The time in seconds for `scroll` and `spin`.
    pub time: f32,
    /// The mesh is an outline: its color, and how much light changes it.
    pub(crate) ink: Option<(Rgb, f32)>,
}

/// The line around a [`Toon`] mesh, drawn as a slightly larger copy of which only the inside shows.
#[derive(Debug, Clone)]
pub struct Outline {
    /// In meters, or as a part of the height of the picture with `on_screen`.
    pub width: f32,
    /// The line is as wide in the distance as it is near.
    pub on_screen: bool,
    /// Its green channel multiplies the width. Load it with [`Texture::decode_linear`].
    pub width_map: Option<Arc<Texture>>,
    /// Default black.
    pub color: Rgb,
    /// How much the look of the surface changes the color, `0..1`. Default 0.
    pub lighting: f32,
}

impl Outline {
    /// A line of `width` meters.
    pub fn new(width: f32, color: impl Into<Rgb>) -> Self {
        Self {
            width,
            on_screen: false,
            width_map: None,
            color: color.into(),
            lighting: 0.0,
        }
    }
}

impl Default for Toon {
    fn default() -> Self {
        Self {
            shade: Rgb::BLACK,
            shade_map: None,
            shift: 0.0,
            shift_map: None,
            shift_scale: 1.0,
            hardness: 0.9,
            evenness: 0.9,
            matcap: None,
            matcap_color: Rgb::WHITE,
            rim: Rgb::BLACK,
            rim_power: 5.0,
            rim_lift: 0.0,
            rim_map: None,
            rim_lighting: 1.0,
            outline: None,
            scroll: Vec2::ZERO,
            spin: 0.0,
            motion_map: None,
            time: 0.0,
            ink: None,
        }
    }
}

/// The colors of a [`Toon`] surface at a point.
pub(crate) struct Drawn {
    pub base: Vec3,
    pub shade: Vec3,
    shift: f32,
    hardness: f32,
    /// The rim and the matcap, and the part of them that needs light.
    rim: Vec3,
    lighting: f32,
}

impl Toon {
    /// The place of the textures at `uv` now, and the cosine and sine of their turn.
    pub(crate) fn place(&self, uv: Vec2) -> (Vec2, Vec2) {
        let speed = match &self.motion_map {
            Some(map) if self.moves() => map.sample(uv).z,
            _ => 1.0,
        };
        let time = self.time * speed;
        let turn = Vec2::from_angle(self.spin * time);
        let middle = Vec2::splat(0.5);
        (
            turned(uv - middle, turn) + middle + self.scroll * time,
            turn,
        )
    }

    pub(crate) fn moves(&self) -> bool {
        self.time != 0.0 && (self.scroll != Vec2::ZERO || self.spin != 0.0)
    }

    /// The colors where the surface has the color `base` and the normal `n`, seen from `v`.
    /// `sample` reads a texture there.
    pub(crate) fn at(
        &self,
        base: Vec3,
        n: Vec3,
        v: Vec3,
        sample: impl Fn(&Texture) -> glam::Vec4,
    ) -> Drawn {
        let color =
            |map: &Option<Arc<Texture>>| map.as_ref().map_or(Vec3::ONE, |m| sample(m).truncate());
        let shift = self.shift_map.as_ref().map_or(0.0, |m| sample(m).x);
        let edge = (1.0 - n.dot(v) + self.rim_lift).clamp(0.0, 1.0);
        let mut rim = self.rim.0 * edge.powf(self.rim_power.max(1e-5));
        if let Some(matcap) = &self.matcap {
            rim += self.matcap_color.0 * matcap.sample(matcap_uv(n, v)).truncate();
        }
        Drawn {
            base,
            shade: self.shade.0 * color(&self.shade_map),
            shift: self.shift + shift * self.shift_scale,
            hardness: self.hardness,
            rim: rim * color(&self.rim_map),
            lighting: self.rim_lighting.clamp(0.0, 1.0),
        }
    }
}

/// `v` turned as the textures of `KHR_texture_transform`: `turn` holds the cosine and the sine.
pub(crate) fn turned(v: Vec2, turn: Vec2) -> Vec2 {
    Vec2::new(turn.x * v.x + turn.y * v.y, turn.x * v.y - turn.y * v.x)
}

/// The place on the picture of a ball that faces the same way.
fn matcap_uv(n: Vec3, v: Vec3) -> Vec2 {
    let x = Vec3::new(v.z, 0.0, -v.x).normalize_or(Vec3::X);
    let y = v.cross(x);
    Vec2::new(x.dot(n), -y.dot(n)) * 0.495 + 0.5
}

impl Drawn {
    /// How lit the surface is where the direction of the light has the cosine `cos` to it.
    pub(crate) fn lit(&self, cos: f32) -> f32 {
        let half = (1.0 - self.hardness).max(1e-3);
        ((cos + self.shift + half) / (2.0 * half)).clamp(0.0, 1.0)
    }

    /// The part of the rim that glows by itself.
    pub(crate) fn glow(&self) -> Vec3 {
        self.rim * (1.0 - self.lighting)
    }

    /// The part of the rim that is a color, which light falls on.
    pub(crate) fn sheen(&self) -> Vec3 {
        self.rim * self.lighting
    }
}

impl Material {
    /// An anime surface with a color in the light and one in the shade, see [`Toon`].
    pub fn toon(color: impl Into<Rgb>, shade: impl Into<Rgb>) -> Self {
        Self {
            toon: Some(Toon {
                shade: shade.into(),
                ..Toon::default()
            }),
            ..Self::standard(color)
        }
    }

    /// Draws a line around a [`Material::toon`].
    pub fn outline(mut self, outline: Outline) -> Self {
        self.toon.get_or_insert_default().outline = Some(outline);
        self
    }

    /// The light of a drawing, for the surfaces that have it.
    pub(crate) fn drawn(&self) -> Option<&Toon> {
        self.toon
            .as_ref()
            .filter(|_| self.shading == Shading::Standard)
    }

    /// A dielectric such as plastic, paint or rubber, with roughness 0.5.
    pub fn standard(color: impl Into<Rgb>) -> Self {
        Self {
            color: color.into(),
            roughness: 0.5,
            ..Default::default()
        }
    }

    /// A metal. Its reflections take its color. `roughness` is `0..1`.
    pub fn metal(color: impl Into<Rgb>, roughness: f32) -> Self {
        Self {
            color: color.into(),
            metalness: 1.0,
            roughness,
            ..Default::default()
        }
    }

    /// Clear glass for path tracing, see [`Material::transmission`]. `roughness` 0 is polished,
    /// 0.3 is frosted.
    pub fn glass(roughness: f32) -> Self {
        Self {
            transmission: 1.0,
            roughness,
            ..Default::default()
        }
    }

    /// Metal with the marks of a brush along `+U` for path tracing, see [`Material::anisotropy`].
    pub fn brushed(color: impl Into<Rgb>, roughness: f32) -> Self {
        Self::metal(color, roughness).anisotropy(0.8, std::f32::consts::FRAC_PI_2)
    }

    /// A soap bubble for path tracing: only a film, see [`Material::film_thickness`].
    pub fn bubble(thickness: f32) -> Self {
        Self::glass(0.0).thin().film(thickness, 1.33)
    }

    /// Skin for path tracing, see [`Material::subsurface`]. `size` is 1 for a scene in meters,
    /// and smaller for a small figure: 0.1 for one of 17 cm.
    pub fn skin(color: impl Into<Rgb>, size: f32) -> Self {
        let skin = Self::standard(color).roughness(0.45);
        let radius = skin.subsurface_radius * size;
        skin.subsurface(1.0, radius)
    }

    /// The skin of a face for path tracing: [`Material::skin`] below a thin layer of oil, so that
    /// it has a wide soft shine and a small sharp one. Add pores with [`noise::pores`] and
    /// [`Material::bump`], and [`Material::wrinkles`] for expressions.
    ///
    /// [`noise::pores`]: crate::noise::pores
    pub fn face(color: impl Into<Rgb>, size: f32) -> Self {
        let mut face = Self::skin(color, size).roughness(0.55).clearcoat(0.35);
        face.clearcoat_roughness = 0.28;
        face
    }

    /// Matte cloth with a soft shine at its edges for path tracing, see [`Material::sheen`].
    pub fn cloth(color: impl Into<Rgb>, sheen: f32) -> Self {
        let mut cloth = Self::standard(color).roughness(0.9).specular(0.3);
        cloth.sheen = sheen;
        cloth
    }

    /// Hair, fur, feathers or grass for path tracing, see [`Material::hair`]. A `roughness` of
    /// 0.2 is shiny hair and 0.5 is dull wool.
    pub fn hair(color: impl Into<Rgb>, roughness: f32) -> Self {
        Self {
            hair: true,
            ..Self::standard(color).roughness(roughness)
        }
    }

    /// A surface without lighting, three.js `MeshBasicMaterial`.
    pub fn unlit(color: impl Into<Rgb>) -> Self {
        Self {
            shading: Shading::Unlit,
            color: color.into(),
            ..Default::default()
        }
    }

    /// Pure light: unlit, additive and without fog. It emits `color * intensity`, and bright
    /// values bloom.
    pub fn glow(color: impl Into<Rgb>, intensity: f32) -> Self {
        Self::unlit(color.into() * intensity).additive().no_fog()
    }

    /// A surface that shows only the shadows on it, three.js `ShadowMaterial`. `opacity` is
    /// the darkness of the shadows.
    pub fn shadow_catcher(opacity: f32) -> Self {
        Self {
            shading: Shading::ShadowCatcher,
            opacity,
            ..Default::default()
        }
    }

    /// World space normals as colors, for debugging.
    pub fn normals() -> Self {
        Self {
            shading: Shading::Normals,
            ..Default::default()
        }
    }

    /// Sets the base color.
    pub fn color(mut self, color: impl Into<Rgb>) -> Self {
        self.color = color.into();
        self
    }

    /// Sets the metalness, `0..1`.
    pub fn metalness(mut self, metalness: f32) -> Self {
        self.metalness = metalness;
        self
    }

    /// Sets the roughness, `0..1`.
    pub fn roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// Sets the emitted light to `color * intensity`. Lighting does not change it. Above
    /// about 1 it blooms.
    pub fn emissive(mut self, color: impl Into<Rgb>, intensity: f32) -> Self {
        self.emissive = color.into();
        self.emissive_intensity = intensity;
        self
    }

    /// Sets the glossy top layer, `0..1`.
    pub fn clearcoat(mut self, amount: f32) -> Self {
        self.clearcoat = amount;
        self
    }

    /// Sets the strength of the mirror layer, `0..1`, see [`Material::specular`].
    pub fn specular(mut self, amount: f32) -> Self {
        self.specular = amount;
        self
    }

    /// Lets light spread under the surface, see [`Material::subsurface`].
    pub fn subsurface(mut self, amount: f32, radius: Vec3) -> Self {
        self.subsurface = amount;
        self.subsurface_radius = radius;
        self
    }

    /// Sets the shine of fibers, see [`Material::sheen`].
    pub fn sheen(mut self, amount: f32, color: impl Into<Rgb>, roughness: f32) -> Self {
        self.sheen = amount;
        self.sheen_color = color.into();
        self.sheen_roughness = roughness;
        self
    }

    /// Stretches the highlights as on brushed metal, see [`Material::anisotropy`]. `rotation` is
    /// in radians.
    pub fn anisotropy(mut self, amount: f32, rotation: f32) -> Self {
        self.anisotropy = amount;
        self.anisotropy_rotation = rotation;
        self
    }

    /// Puts a film with the colors of soap on the surface, see [`Material::film_thickness`].
    pub fn film(mut self, thickness: f32, ior: f32) -> Self {
        self.film_thickness = thickness;
        self.film_ior = ior;
        self
    }

    /// Makes glass split light into a rainbow, see [`Material::dispersion`].
    pub fn dispersion(mut self, amount: f32) -> Self {
        self.dispersion = amount;
        self
    }

    /// Sets how much light goes through, see [`Material::transmission`].
    pub fn transmission(mut self, amount: f32) -> Self {
        self.transmission = amount;
        self
    }

    /// Sets the refractive index, see [`Material::ior`].
    pub fn ior(mut self, ior: f32) -> Self {
        self.ior = ior;
        self
    }

    /// Colors the inside of glass: white light is `color` after `distance` meters.
    pub fn attenuation(mut self, color: impl Into<Rgb>, distance: f32) -> Self {
        self.attenuation_color = color.into();
        self.attenuation_distance = distance;
        self
    }

    /// Makes glass a pane without an inside, see [`Material::thin`].
    pub fn thin(mut self) -> Self {
        self.thin = true;
        self
    }

    /// Sets the multiplier for the light of the environment.
    pub fn env_intensity(mut self, intensity: f32) -> Self {
        self.env_intensity = intensity;
        self
    }

    /// Shows the scene mirrored in its [`Reflector`](crate::Reflector) instead of the
    /// environment reflection. `amount` is `0..1`, and roughness blurs the mirror image.
    pub fn reflection(mut self, amount: f32) -> Self {
        self.reflection = amount.clamp(0.0, 1.0);
        self
    }

    /// Sets the opacity, `0..1`.
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// Makes the surface add its light to the color behind it, see [`Blending::Additive`].
    pub fn additive(mut self) -> Self {
        self.blending = Blending::Additive;
        self.transparent = true;
        self
    }

    /// Blends the surface also at opacity 1.
    pub fn transparent(mut self) -> Self {
        self.transparent = true;
        self
    }

    /// Draws both sides of each triangle.
    pub fn double_sided(self) -> Self {
        self.side(Side::Double)
    }

    /// Sets the side of the triangles that the renderer draws.
    pub fn side(mut self, side: Side) -> Self {
        self.side = side;
        self
    }

    /// Shades with face normals, for a faceted look.
    pub fn flat(mut self) -> Self {
        self.flat_shading = true;
        self
    }

    /// Sets the base color texture.
    pub fn map(mut self, texture: impl Into<Arc<Texture>>) -> Self {
        self.map = Some(texture.into());
        self
    }

    /// Sets the emissive texture.
    pub fn emissive_map(mut self, texture: impl Into<Arc<Texture>>) -> Self {
        self.emissive_map = Some(texture.into());
        self
    }

    /// Sets the normal map.
    pub fn normal_map(mut self, texture: impl Into<Arc<Texture>>) -> Self {
        self.normal_map = Some(texture.into());
        self
    }

    /// Sets how much the normal map bends the normals.
    pub fn normal_scale(mut self, scale: f32) -> Self {
        self.normal_scale = scale;
        self
    }

    /// Bends the light by the heights in a texture. `height` is that of white over black in
    /// meters, see [`Material::bump_map`].
    pub fn bump(mut self, texture: impl Into<Arc<Texture>>, height: f32) -> Self {
        self.bump_map = Some(texture.into());
        self.bump_height = height;
        self
    }

    /// Adds lines that get deep with the morph target `shape`, see [`Wrinkles`].
    pub fn wrinkle(mut self, texture: impl Into<Arc<Texture>>, height: f32, shape: usize) -> Self {
        self.wrinkles.push(Wrinkles {
            map: texture.into(),
            height,
            shape: Some(shape),
        });
        self
    }

    /// Lets the red channel of a texture multiply a number of the material: where glass is
    /// frosted, where paint is worn off, how thick an oil film is.
    ///
    /// ```rust
    /// use fframes::three_d::*;
    ///
    /// let ball = Geometry::sphere(1.0, 64, 32);
    /// let smears = Texture::bake_values(&ball, 1024, |p, _| 0.5 + 0.5 * noise::fbm(p * 6.0, 5));
    /// let floor = Material::standard(0x223344)
    ///     .roughness(0.7)
    ///     .value_map(MaterialValue::Roughness, smears);
    /// ```
    pub fn value_map(mut self, value: MaterialValue, texture: impl Into<Arc<Texture>>) -> Self {
        self.value_maps.push(ValueMap {
            value,
            texture: texture.into(),
            channel: TextureChannel::Red,
            low: 0.0,
        });
        self
    }

    /// The material at a place of its texture, with the [`Material::value_maps`] applied.
    pub(crate) fn at(&self, uv: Vec2) -> Self {
        let mut m = self.clone();
        for map in &self.value_maps {
            let texel = map.texture.sample(uv)[map.channel as usize];
            *m.number(map.value) *= map.low + (1.0 - map.low) * texel;
        }
        m
    }

    fn number(&mut self, value: MaterialValue) -> &mut f32 {
        match value {
            MaterialValue::Roughness => &mut self.roughness,
            MaterialValue::Metalness => &mut self.metalness,
            MaterialValue::Specular => &mut self.specular,
            MaterialValue::Transmission => &mut self.transmission,
            MaterialValue::Subsurface => &mut self.subsurface,
            MaterialValue::Sheen => &mut self.sheen,
            MaterialValue::SheenRoughness => &mut self.sheen_roughness,
            MaterialValue::Clearcoat => &mut self.clearcoat,
            MaterialValue::ClearcoatRoughness => &mut self.clearcoat_roughness,
            MaterialValue::Anisotropy => &mut self.anisotropy,
            MaterialValue::FilmThickness => &mut self.film_thickness,
        }
    }

    /// Sets the ambient occlusion map.
    pub fn ao_map(mut self, texture: impl Into<Arc<Texture>>) -> Self {
        self.ao_map = Some(texture.into());
        self
    }

    /// Turns off the scene fog for this surface.
    pub fn no_fog(mut self) -> Self {
        self.fog = false;
        self
    }

    /// The part of each color that glass takes away per meter.
    pub(crate) fn absorption(&self) -> Vec3 {
        let distance = self.attenuation_distance;
        if !(distance > 0.0 && distance.is_finite()) {
            return Vec3::ZERO;
        }
        self.attenuation_color
            .0
            .clamp(Vec3::splat(1e-4), Vec3::ONE)
            .map(|c| -c.ln() / distance)
    }

    /// Whether the renderer draws the surface in the blended pass.
    pub(crate) fn is_blended(&self) -> bool {
        self.transparent || self.opacity < 1.0 || self.blending == Blending::Additive
    }
}
