//! What brings a face to life: eyes, a mouth that speaks, and blinking.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use glam::{Vec2, Vec3, vec2, vec3};

use crate::trace::hash;
use crate::{Geometry, Material, Node, NodeId, Rgb, Scene, Texture, noise};

/// An eye with a white, an iris and a clear cornea in front of it that bends light, as a real one
/// has. Path tracing shows it best. It looks along +Z.
///
/// ```rust
/// use fframes::three_d::*;
///
/// let mut scene = Scene::new();
/// let eye = Eye::new(0.012, 0x4a7fb0);
/// let left = scene.add_eye(None, &eye);
/// scene[left].position = vec3(-0.032, 1.62, 0.09);
/// scene.look_at(left, vec3(0.4, 1.5, 2.0), Vec3::Z, 0.6);
/// ```
#[derive(Debug, Clone)]
pub struct Eye {
    /// The radius of the ball in meters, 0.012 for a human.
    pub radius: f32,
    /// How wide the pupil is, as a part of the iris: 0.25 in the sun, 0.6 in the dark. Default 0.38.
    pub pupil: f32,
    white: Arc<Geometry>,
    cornea: Arc<Geometry>,
    white_look: Material,
    iris_look: Material,
}

/// The parts of a human eye for a ball with the radius 1.
const IRIS: f32 = 0.49;
const CORNEA: f32 = 0.65;

impl Eye {
    /// An eye with an iris of the color `iris`.
    pub fn new(radius: f32, iris: impl Into<Rgb>) -> Self {
        let color = iris.into();
        let edge = (1.0 - IRIS * IRIS).sqrt();
        // The white, from the edge of the iris to the back, and a short way in.
        let start = IRIS.asin();
        let mut outline: Vec<Vec2> = (0..=40)
            .map(|i| {
                let angle = PI - (PI - start) * i as f32 / 40.0;
                vec2(angle.sin(), angle.cos())
            })
            .collect();
        outline.push(vec2(IRIS * 0.96, edge - 0.03));
        outline.push(vec2(IRIS * 0.9, edge - 0.1));
        let turn = |g: Geometry| g.rotate_x(PI / 2.0).scale(radius, radius, radius);
        let white = turn(Geometry::lathe(&outline, 64));
        let veins = Texture::bake(&white, 512, |p, _| {
            let p = p / radius;
            // Red at the sides, where the lids are.
            let far = ((0.75 - p.z) * 1.4).clamp(0.0, 1.0);
            let line = noise::ridges(p * vec3(2.5, 6.0, 2.5), 4).powi(9);
            let pale = Rgb::linear(0.78, 0.74, 0.70).0;
            Rgb(pale.lerp(Rgb::linear(0.62, 0.16, 0.12).0, far * (0.12 + 0.7 * line)))
        });
        // A lens of water: the cornea in front, and flat behind.
        let middle = edge - (CORNEA * CORNEA - IRIS * IRIS).sqrt();
        let half = (IRIS / CORNEA).asin();
        let mut lens: Vec<Vec2> = vec![vec2(0.0, edge - 0.04), vec2(IRIS * 0.95, edge - 0.04)];
        lens.extend((0..=24).map(|i| {
            let angle = half * (1.0 - i as f32 / 24.0);
            vec2(CORNEA * angle.sin(), middle + CORNEA * angle.cos())
        }));
        // U goes around and V from the pupil to the edge.
        let fibers = Texture::from_fn(1024, 256, move |u, v| {
            let around = vec2((u * TAU).cos(), (u * TAU).sin());
            let place = |fine: f32, deep: f32| vec3(around.x * fine, around.y * fine, v * deep);
            let thread = noise::fbm(place(14.0, 1.6), 4);
            let crypt = noise::noise(place(4.0, 2.5) + 7.3);
            // Lighter around the pupil, dark at the edge.
            let ring = (1.0 - ((v - 0.32) / 0.16).powi(2)).max(0.0);
            let limbus = ((v - 0.8) / 0.2).clamp(0.0, 1.0);
            let bright = (0.55 + 0.75 * thread + 0.25 * crypt + 0.35 * ring).max(0.05);
            let warm = Rgb::linear(0.45, 0.24, 0.07).0;
            let base = color
                .0
                .lerp(warm, 0.45 * ring * (0.6 + crypt).clamp(0.0, 1.0));
            Rgb((base * bright * (1.0 - 0.85 * limbus)).clamp(Vec3::ZERO, Vec3::ONE))
        });
        let mut white_look = Material::standard(Rgb::WHITE)
            .map(veins)
            .roughness(0.35)
            .clearcoat(1.0)
            .subsurface(0.6, vec3(0.08, 0.04, 0.03) * radius);
        white_look.clearcoat_roughness = 0.03;
        Self {
            radius,
            pupil: 0.38,
            white: Arc::new(white),
            cornea: Arc::new(turn(Geometry::lathe(&lens, 64))),
            white_look,
            iris_look: Material::standard(Rgb::WHITE)
                .map(fibers)
                .roughness(0.7)
                .double_sided(),
        }
    }

    /// The parts of the eye, around its middle.
    fn parts(&self) -> [Node; 4] {
        let edge = (1.0 - IRIS * IRIS).sqrt();
        let hole = self.pupil.clamp(0.05, 0.95) * IRIS;
        // A shallow bowl from the pupil to the white.
        let mut iris = Geometry::default();
        const AROUND: u32 = 96;
        for i in 0..=AROUND {
            let u = i as f32 / AROUND as f32;
            let (sin, cos) = (u * TAU).sin_cos();
            for v in [0.0, 0.5, 1.0] {
                let r = hole + (IRIS - hole) * v;
                let z = edge - 0.12 + 0.05 * (1.0 - v);
                iris.positions.push(vec3(cos * r, sin * r, z) * self.radius);
                iris.normals
                    .push(vec3(cos * 0.15, sin * 0.15, 1.0).normalize());
                iris.uvs.push(vec2(u, 0.02 + 0.96 * v));
            }
        }
        for i in 0..AROUND * 3 {
            if i % 3 < 2 {
                iris.indices.extend([i, i + 1, i + 4, i, i + 4, i + 3]);
            }
        }
        iris.update_bounds();
        let dark = Material::standard(Rgb::BLACK).roughness(1.0).specular(0.0);
        let pit = Geometry::circle(hole * 1.15 * self.radius, 48);
        // The cornea bends light like water, so the iris looks larger and closer from the side.
        let clear = Material::glass(0.0).ior(1.376);
        [
            Node::mesh(self.white.clone(), self.white_look.clone()),
            Node::mesh(iris, self.iris_look.clone()),
            Node::mesh(pit, dark).at(0.0, 0.0, (edge - 0.16) * self.radius),
            Node::mesh(self.cornea.clone(), clear),
        ]
    }
}

impl Scene {
    /// Adds an [`Eye`], below `parent` or at the root. Move and turn the returned node, or let it
    /// follow something with [`Scene::look_at`] along `Vec3::Z`.
    pub fn add_eye(&mut self, parent: Option<NodeId>, eye: &Eye) -> NodeId {
        let ball = match parent {
            Some(parent) => self.add_to(parent, Node::group()),
            None => self.add(Node::group()),
        };
        for part in eye.parts() {
            self.add_to(ball, part);
        }
        ball
    }

    /// Sets the weight of a shape by its name on the mesh `node` and on the meshes right below it.
    /// Capital letters do not matter, nor does the name of a mesh in front, as in `Face.blink`.
    /// Returns whether there is such a shape.
    pub fn set_shape(&mut self, node: NodeId, name: &str, weight: f32) -> bool {
        let Some(found) = self.get(node) else {
            return false;
        };
        let mut all = vec![node];
        all.extend(found.children());
        let mut any = false;
        for id in all {
            let Some(mesh) = self[id].mesh_mut() else {
                continue;
            };
            let same = |n: &str| n.eq_ignore_ascii_case(name);
            let last = |n: &str| n.rsplit_once('.').is_some_and(|(_, n)| same(n));
            let targets = &mesh.geometry.morph_targets;
            let find = |is: &dyn Fn(&str) -> bool| {
                let mut targets = targets.iter();
                targets.position(|t| t.name.as_deref().is_some_and(is))
            };
            let index = find(&same).or_else(|| find(&last));
            if let Some(index) = index {
                let count = targets.len();
                mesh.morph_weights
                    .resize(count.max(mesh.morph_weights.len()), 0.0);
                mesh.morph_weights[index] = weight;
                any = true;
            }
        }
        any
    }
}

/// The shape of a speaking mouth. The five vowels are parts of 1, and `open` is how far the mouth
/// is open.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Mouth {
    pub open: f32,
    pub a: f32,
    pub i: f32,
    pub u: f32,
    pub e: f32,
    pub o: f32,
}

impl Mouth {
    fn from_array(open: f32, v: [f32; 5]) -> Self {
        let [a, i, u, e, o] = v;
        Self {
            open,
            a,
            i,
            u,
            e,
            o,
        }
    }

    fn vowels(&self) -> [f32; 5] {
        [self.a, self.i, self.u, self.e, self.o]
    }

    fn mix(&self, b: &Self, t: f32) -> Self {
        let (x, y) = (self.vowels(), b.vowels());
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self::from_array(
            mix(self.open, b.open),
            std::array::from_fn(|k| mix(x[k], y[k])),
        )
    }

    /// Moves the mouth of a mesh. It knows the names of the shapes of `ARKit` (`jawOpen`,
    /// `mouthFunnel` ...), of VRM and `VRoid` (`aa`, `ih`, `ou`, `ee`, `oh`), of Oculus (`viseme_aa`
    /// ...), and `A I U E O` and `あいうえお`. Returns whether the mesh has any of them.
    pub fn apply(&self, scene: &mut Scene, node: NodeId) -> bool {
        const NAMES: [[&str; 5]; 6] = [
            ["aa", "ih", "ou", "ee", "oh"],
            ["viseme_aa", "viseme_I", "viseme_U", "viseme_E", "viseme_O"],
            ["vrc.v_aa", "vrc.v_ih", "vrc.v_ou", "vrc.v_e", "vrc.v_oh"],
            [
                "Fcl_MTH_A",
                "Fcl_MTH_I",
                "Fcl_MTH_U",
                "Fcl_MTH_E",
                "Fcl_MTH_O",
            ],
            ["A", "I", "U", "E", "O"],
            ["あ", "い", "う", "え", "お"],
        ];
        for names in NAMES {
            let mut any = false;
            for (name, weight) in names.into_iter().zip(self.vowels()) {
                any |= scene.set_shape(node, name, weight * self.open);
            }
            if any {
                return true;
            }
        }
        let v = self.vowels();
        let sum = |parts: [f32; 5]| -> f32 { v.iter().zip(parts).map(|(v, p)| v * p).sum() };
        let shapes = [
            ("jawOpen", sum([0.7, 0.18, 0.2, 0.36, 0.45])),
            ("mouthFunnel", sum([0.05, 0.0, 0.35, 0.0, 0.65])),
            ("mouthPucker", sum([0.0, 0.0, 0.75, 0.0, 0.3])),
            ("mouthStretchLeft", sum([0.05, 0.45, 0.0, 0.3, 0.0])),
            ("mouthStretchRight", sum([0.05, 0.45, 0.0, 0.3, 0.0])),
            ("mouthSmileLeft", sum([0.0, 0.25, 0.0, 0.15, 0.0])),
            ("mouthSmileRight", sum([0.0, 0.25, 0.0, 0.15, 0.0])),
            ("mouthLowerDownLeft", sum([0.3, 0.25, 0.0, 0.3, 0.1])),
            ("mouthLowerDownRight", sum([0.3, 0.25, 0.0, 0.3, 0.1])),
        ];
        let mut any = false;
        for (name, weight) in shapes {
            let weight = weight * self.open;
            any |= scene.set_shape(node, name, weight);
            // Some exporters write `mouthSmile_L`.
            for (long, short) in [("Left", "_L"), ("Right", "_R")] {
                if let Some(name) = name.strip_suffix(long) {
                    any |= scene.set_shape(node, &format!("{name}{short}"), weight);
                }
            }
        }
        any
    }
}

/// The mouth of a speaker over time, from a recording or from sounds with their times.
///
/// ```rust,ignore
/// // In the constructor, from the samples of the speech:
/// let lips = LipSync::from_audio(&samples, 48_000);
///
/// // In render_frame:
/// lips.at(time).apply(&mut scene, face);
/// scene.set_shape(face, "blink", blink(time, 1));
/// ```
#[derive(Debug, Clone)]
pub struct LipSync {
    /// A shape for each step.
    steps: Vec<Mouth>,
}

/// The steps of a lip sync for each second.
const STEPS: f32 = 100.0;
/// The first two resonances of the mouth of a man for a, i, u, e and o in Hertz.
const VOWELS: [(f32, f32); 5] = [
    (740.0, 1180.0),
    (290.0, 2250.0),
    (320.0, 1050.0),
    (500.0, 1850.0),
    (500.0, 830.0),
];

impl LipSync {
    /// Listens to speech: `samples` of one channel at `rate` samples per second. It hears the vowels
    /// by the resonances of the mouth, in any language and for high and low voices. Music and noise
    /// below the voice disturb it. When the times of the sounds are known,
    /// [`LipSync::from_sounds`] is more exact.
    pub fn from_audio(samples: &[f32], rate: u32) -> Self {
        // About 10 kHz is enough for the vowels.
        let every = (rate as f32 / 10_000.0).round().max(1.0) as usize;
        let low: Vec<f32> = (samples.chunks(every))
            .map(|c| c.iter().sum::<f32>() / c.len() as f32)
            .collect();
        let slow = rate as f32 / every as f32;
        let window = (slow * 0.03) as usize;
        let count = (samples.len() as f32 / rate as f32 * STEPS).ceil() as usize;
        struct Heard {
            loud: f32,
            hiss: bool,
            tones: Option<(f32, f32)>,
        }
        let heard: Vec<Heard> = (0..count)
            .map(|i| {
                let middle = i as f32 / STEPS;
                let part = |v: &[f32], rate: f32, size: usize| -> Vec<f32> {
                    let start = ((middle * rate) as usize).saturating_sub(size / 2);
                    v.get(start..(start + size).min(v.len()))
                        .unwrap_or_default()
                        .to_vec()
                };
                let near = part(&low, slow, window);
                let power =
                    |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32;
                // How much changes from one sample to the next: a lot in s and sh.
                let full = part(samples, rate as f32, (rate as f32 * 0.03) as usize);
                let steps: Vec<f32> = full.windows(2).map(|w| w[1] - w[0]).collect();
                let speed = 2.0 * (PI * 3000.0 / rate as f32).sin();
                let hiss = power(&steps) > power(&full) * speed * speed;
                let loud = power(&full).sqrt();
                Heard {
                    loud,
                    hiss,
                    tones: if hiss { None } else { resonances(&near, slow) },
                }
            })
            .collect();
        // The loud parts tell how loud this speaker is.
        let mut levels: Vec<f32> = heard.iter().map(|h| h.loud).collect();
        levels.sort_by(f32::total_cmp);
        let top = levels
            .get(levels.len() * 95 / 100)
            .copied()
            .unwrap_or(0.0)
            .max(1e-5);
        // A short throat has higher resonances. Take the size that fits all vowels best.
        let distance = |(a, b): (f32, f32), (x, y): (f32, f32)| {
            ((a / x).log2() * 1.3).powi(2) + (b / y).log2().powi(2)
        };
        let voiced: Vec<(f32, f32)> = (heard.iter())
            .filter(|h| h.loud > top * 0.2)
            .filter_map(|h| h.tones)
            .collect();
        let cost = |size: f32| -> f32 {
            let best = |(a, b): &(f32, f32)| {
                let near = VOWELS.map(|v| distance((a / size, b / size), v));
                near.into_iter().fold(0.3, f32::min)
            };
            voiced.iter().map(best).sum::<f32>() + (size - 1.1).abs() * voiced.len() as f32 * 0.02
        };
        let size = (0..=12)
            .map(|i| 0.9 + 0.05 * i as f32)
            .min_by(|a, b| cost(*a).total_cmp(&cost(*b)))
            .unwrap_or(1.0);
        let steps: Vec<Mouth> = (heard.iter())
            .map(|h| {
                let level = 20.0 * (h.loud / top).max(1e-6).log10();
                let open = ((level + 30.0) / 24.0).clamp(0.0, 1.0);
                match h.tones {
                    Some((a, b)) => {
                        let near =
                            VOWELS.map(|v| (-distance((a / size, b / size), v) / 0.05).exp());
                        let all = near.iter().sum::<f32>().max(1e-6);
                        Mouth::from_array(open, near.map(|x| x / all))
                    }
                    // Teeth together for s and sh.
                    None if h.hiss => Mouth::from_array(open * 0.45, [0.0, 0.75, 0.25, 0.0, 0.0]),
                    None => Mouth::from_array(open * 0.5, [0.4, 0.2, 0.2, 0.2, 0.0]),
                }
            })
            .collect();
        Self { steps }.smooth(0.022)
    }

    /// The sounds of speech with their start and end in seconds, for example the morae that
    /// `AivisSpeech` and VOICEVOX return, or phonemes. It takes kana, romaji and the usual letters for
    /// phonemes. m, b and p close the lips. Other sounds, such as `pau`, close the mouth softly.
    pub fn from_sounds<S: AsRef<str>>(sounds: impl IntoIterator<Item = (S, f32, f32)>) -> Self {
        let sounds: Vec<_> = sounds.into_iter().collect();
        let end = sounds.iter().map(|s| s.2).fold(0.0, f32::max);
        let mut steps =
            vec![Mouth::default(); (end.clamp(0.0, 36_000.0) * STEPS).ceil() as usize + 1];
        let mut last = [0.0; 5];
        for (sound, from, to) in &sounds {
            let (vowel, closes) = shape_of(sound.as_ref());
            let first = (from.max(0.0) * STEPS) as usize;
            let stop = ((to.max(0.0) * STEPS) as usize).min(steps.len());
            for (i, step) in steps.iter_mut().enumerate().take(stop).skip(first) {
                let part = (i - first) as f32 / (stop - first).max(1) as f32;
                if closes && part < 0.35 {
                    *step = Mouth::from_array(0.0, last);
                } else if let Some(v) = vowel {
                    let mut vowels = [0.0; 5];
                    vowels[v] = 1.0;
                    last = vowels;
                    *step = Mouth::from_array(if v == 1 || v == 2 { 0.8 } else { 1.0 }, vowels);
                } else {
                    *step = Mouth::from_array(if closes { 0.0 } else { 0.12 }, last);
                }
            }
        }
        Self { steps }.smooth(0.03)
    }

    /// The length of the speech in seconds.
    pub fn length(&self) -> f32 {
        self.steps.len() as f32 / STEPS
    }

    /// The mouth at `time` seconds. It is closed before and after the speech.
    pub fn at(&self, time: f32) -> Mouth {
        let x = time * STEPS;
        if !(x >= 0.0 && x < self.steps.len() as f32) {
            return Mouth::default();
        }
        let i = x as usize;
        let next = self.steps.get(i + 1).copied().unwrap_or_default();
        self.steps[i].mix(&next, x.fract())
    }

    /// Lips have a weight: no movement is faster than about `seconds`.
    fn smooth(self, seconds: f32) -> Self {
        let reach = (seconds * STEPS * 2.5).ceil() as i32;
        let width = seconds * STEPS;
        let steps = (0..self.steps.len() as i32)
            .map(|i| {
                let (mut open, mut vowels, mut all, mut voiced) = (0.0, [0.0; 5], 0.0, 1e-6);
                for k in -reach..=reach {
                    let weight = (-0.5 * (k as f32 / width).powi(2)).exp();
                    all += weight;
                    let near = usize::try_from(i + k).ok().and_then(|i| self.steps.get(i));
                    if let Some(step) = near {
                        open += step.open * weight;
                        // The form of a loud sound counts more.
                        let weight = weight * (step.open + 0.02);
                        voiced += weight;
                        for (sum, v) in vowels.iter_mut().zip(step.vowels()) {
                            *sum += v * weight;
                        }
                    }
                }
                Mouth::from_array(open / all, vowels.map(|v| v / voiced))
            })
            .collect();
        Self { steps }
    }
}

/// The vowel of a sound as a place in a, i, u, e, o, and whether the lips close before it.
fn shape_of(sound: &str) -> (Option<usize>, bool) {
    const KANA: [&str; 5] = [
        "あかさたなはまやらわがざだばぱぁゃゎアカサタナハマヤラワガザダバパァャヮ",
        "いきしちにひみりぎじぢびぴぃイキシチニヒミリギジヂビピィ",
        "うくすつぬふむゆるぐずづぶぷぅゅウクスツヌフムユルグズヅブプゥュヴ",
        "えけせてねへめれげぜでべぺぇエケセテネヘメレゲゼデベペェ",
        "おこそとのほもよろをごぞどぼぽぉょオコソトノホモヨロヲゴゾドボポォョ",
    ];
    const CLOSED: &str = "まみむめもばびぶべぼぱぴぷぺぽマミムメモバビブベボパピプペポ";
    let closes = sound.chars().next().is_some_and(|c| CLOSED.contains(c));
    let kana = sound
        .chars()
        .rev()
        .find_map(|c| KANA.iter().position(|k| k.contains(c)));
    if kana.is_some() {
        return (kana, closes);
    }
    let low = sound
        .trim()
        .trim_end_matches(|c: char| c.is_ascii_digit())
        .to_lowercase();
    if [
        "pau", "sil", "sp", "", "n", "cl", "q", "ん", "ン", "っ", "ッ",
    ]
    .contains(&low.as_str())
    {
        return (None, false);
    }
    let closes = low.starts_with(['m', 'b', 'p']);
    // The two letters of ARPAbet first, then the last vowel of a syllable.
    let two = match low.as_str() {
        "aa" | "ae" | "ah" | "ay" | "aw" => Some(0),
        "iy" | "ih" => Some(1),
        "uw" | "uh" | "w" => Some(2),
        "eh" | "ey" | "er" => Some(3),
        "ao" | "ow" | "oy" => Some(4),
        _ => None,
    };
    let letter = |c: char| match c {
        'a' | 'ɑ' | 'æ' | 'ʌ' | 'ɐ' => Some(0),
        'i' | 'ɪ' | 'y' => Some(1),
        'u' | 'ʊ' | 'ɯ' | 'w' => Some(2),
        'e' | 'ɛ' | 'ə' | 'ɜ' => Some(3),
        'o' | 'ɔ' => Some(4),
        _ => None,
    };
    (two.or_else(|| low.chars().rev().find_map(letter)), closes)
}

/// The first two resonances of the mouth in a piece of sound, by linear prediction (Atal 1971).
fn resonances(samples: &[f32], rate: f32) -> Option<(f32, f32)> {
    const ORDER: usize = 12;
    if samples.len() < ORDER * 4 {
        return None;
    }
    let n = samples.len();
    // Lift the high tones, and fade the ends.
    let x: Vec<f64> = (0..n)
        .map(|i| {
            let before = if i > 0 { samples[i - 1] } else { 0.0 };
            let fade = 0.54 - 0.46 * (TAU * i as f32 / (n - 1) as f32).cos();
            f64::from((samples[i] - 0.95 * before) * fade)
        })
        .collect();
    let mut r = [0.0; ORDER + 1];
    for (lag, sum) in r.iter_mut().enumerate() {
        *sum = x[lag..].iter().zip(&x).map(|(a, b)| a * b).sum();
    }
    if r[0] < 1e-9 {
        return None;
    }
    r[0] *= 1.0001;
    // Levinson and Durbin.
    let mut a = [0.0; ORDER + 1];
    a[0] = 1.0;
    let mut error = r[0];
    for i in 1..=ORDER {
        let sum: f64 = (0..i).map(|j| a[j] * r[i - j]).sum();
        let k = -sum / error;
        let old = a;
        for j in 1..=i {
            a[j] = old[j] + k * old[i - j];
        }
        error *= 1.0 - k * k;
        if error <= 0.0 {
            return None;
        }
    }
    // The peaks of the spectrum of the mouth.
    let level = |hertz: f64| {
        let w = std::f64::consts::TAU * hertz / f64::from(rate);
        let (mut re, mut im) = (0.0, 0.0);
        for (k, a) in a.iter().enumerate() {
            re += a * (w * k as f64).cos();
            im -= a * (w * k as f64).sin();
        }
        // In decibels.
        -10.0 * (re * re + im * im).max(1e-30).log10()
    };
    let step = 20.0;
    let levels: Vec<f64> = (0..200).map(|i| level(f64::from(i) * step)).collect();
    let peaks: Vec<f32> = (10..190)
        .filter(|&i| levels[i] > levels[i - 1] && levels[i] >= levels[i + 1])
        .map(|i| i as f32 * step as f32)
        .collect();
    let first = *peaks.iter().find(|p| (200.0..1150.0).contains(*p))?;
    // Two resonances that are close together make one peak, as in o.
    let second = (peaks.iter().copied()).find(|p| *p > first + 150.0 && *p < 3400.0);
    let height = |hertz: f32| levels[(hertz / step as f32) as usize];
    let second = match second {
        // Far away and faint: that is the third one, and the second hides beside the first.
        Some(p) if p > 1900.0 * (first / 500.0).max(1.0) && height(first) - height(p) > 20.0 => {
            first * 1.6
        }
        Some(p) => p,
        None => first * 1.6,
    };
    Some((first, second))
}

/// How far the lids are closed at `time`, `0..1`: a blink every 2 to 6 seconds, sometimes two.
/// Each `seed` is another person. Give it to the shapes `eyeBlinkLeft` and `eyeBlinkRight`, or to
/// `blink`.
pub fn blink(time: f32, seed: u32) -> f32 {
    const EVERY: f32 = 3.7;
    let slot = (time / EVERY).floor();
    let random = |slot: f32, k: u32| {
        (hash(seed ^ hash(slot as i32 as u32 ^ hash(k))) >> 8) as f32 / 16_777_216.0
    };
    // Down in 0.07 s, and up slower.
    let lid = |t: f32| {
        if !(0.0..0.26).contains(&t) {
            return 0.0;
        }
        let part = if t < 0.07 {
            t / 0.07
        } else {
            ((0.26 - t) / 0.17).min(1.0)
        };
        part * part * (3.0 - 2.0 * part)
    };
    let one = |slot: f32| {
        let start = slot * EVERY + random(slot, 0) * (EVERY - 0.7);
        let twice = if random(slot, 1) < 0.15 {
            lid(time - start - 0.3)
        } else {
            0.0
        };
        lid(time - start).max(twice)
    };
    one(slot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MorphTarget;

    /// A voice: pulses at `pitch` through two resonances.
    fn say(vowel: (f32, f32), size: f32, pitch: f32, seconds: f32, rate: u32) -> Vec<f32> {
        let fs = rate as f32;
        let mut out: Vec<f32> = (0..(seconds * fs) as usize)
            .map(|i| {
                if (i as f32 % (fs / pitch)) < 1.0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        // Vocal cords are softer than pulses.
        let mut soft = 0.0;
        for x in &mut out {
            soft += (*x - soft) * 0.12;
            *x = soft;
        }
        for (hertz, width) in [
            (vowel.0 * size, 80.0),
            (vowel.1 * size, 110.0),
            (2900.0 * size, 180.0),
        ] {
            let r = (-PI * width / fs).exp();
            let (b, c) = (2.0 * r * (TAU * hertz / fs).cos(), -r * r);
            let (mut y1, mut y2) = (0.0, 0.0);
            for x in &mut out {
                let y = *x * (1.0 - b - c) + b * y1 + c * y2;
                (y2, y1) = (y1, y);
                *x = y;
            }
        }
        out
    }

    #[test]
    fn vowels_are_heard_for_all_voices() {
        for (size, pitch) in [(1.0, 110.0), (1.17, 210.0), (1.3, 270.0)] {
            let mut sound = Vec::new();
            for v in VOWELS {
                sound.extend(say(v, size, pitch, 0.4, 44_100));
                sound.extend(vec![0.0; 44_100 / 5]);
            }
            let lips = LipSync::from_audio(&sound, 44_100);
            for k in 0..5 {
                let mouth = lips.at(0.6 * k as f32 + 0.2);
                let v = mouth.vowels();
                let best = (0..5).max_by(|a, b| v[*a].total_cmp(&v[*b])).unwrap();
                assert_eq!(best, k, "size {size}: {mouth:?}");
                assert!(mouth.open > 0.5, "{mouth:?}");
                assert!(lips.at(0.6 * k as f32 + 0.5).open < 0.1);
            }
            assert_eq!(lips.at(-1.0), Mouth::default());
            assert_eq!(lips.at(99.0), Mouth::default());
        }
    }

    #[test]
    fn hiss_shows_the_teeth_and_silence_closes_the_mouth() {
        let noise = |i: u32| hash(i) as f32 / u32::MAX as f32 - 0.5;
        let hiss: Vec<f32> = (0..48_000).map(|i| noise(i) - noise(i + 1)).collect();
        let mouth = LipSync::from_audio(&hiss, 48_000).at(0.5);
        assert!(mouth.i > 0.6 && mouth.open < 0.6, "{mouth:?}");
        assert!(LipSync::from_audio(&vec![0.0; 48_000], 48_000).at(0.5).open < 0.01);
        assert_eq!(LipSync::from_audio(&[], 48_000).at(0.0), Mouth::default());
    }

    #[test]
    fn sounds_with_times_make_their_shapes() {
        let lips = LipSync::from_sounds([
            ("こ", 0.0, 0.2),
            ("ん", 0.2, 0.35),
            ("に", 0.35, 0.55),
            ("ば", 0.55, 0.85),
            ("pau", 0.85, 1.3),
        ]);
        assert!(lips.at(0.1).o > 0.8 && lips.at(0.1).open > 0.7);
        assert!(lips.at(0.28).open < 0.35);
        assert!(lips.at(0.45).i > 0.8);
        // The lips meet for b, and open for a.
        assert!(lips.at(0.6).open < 0.25, "{:?}", lips.at(0.6));
        assert!(lips.at(0.78).a > 0.9 && lips.at(0.78).open > 0.8);
        assert!(lips.at(1.2).open < 0.2);
        for (sound, vowel) in [
            ("ka", 0),
            ("kyo", 4),
            ("AA1", 0),
            ("iy", 1),
            ("シュ", 2),
            ("tə", 3),
        ] {
            assert_eq!(shape_of(sound).0, Some(vowel), "{sound}");
        }
        assert_eq!(shape_of("pa"), (Some(0), true));
        assert_eq!(shape_of("m"), (None, true));
    }

    #[test]
    fn mouths_move_the_shapes_they_find() {
        let face = |names: &[&str]| {
            let mut g = Geometry::plane(1.0, 1.0);
            g.morph_targets = (names.iter())
                .map(|n| MorphTarget {
                    name: Some((*n).to_owned()),
                    positions: vec![Vec3::Z; 4],
                    normals: Vec::new(),
                })
                .collect();
            let mut scene = Scene::new();
            let group = scene.add(Node::group());
            let id = scene.add_to(group, Node::mesh(g, Material::default()));
            (scene, group, id)
        };
        let mouth = Mouth {
            open: 0.5,
            o: 1.0,
            ..Mouth::default()
        };
        let (mut scene, group, id) = face(&["blink", "Aa", "Oh"]);
        assert!(mouth.apply(&mut scene, group));
        assert_eq!(scene[id].as_mesh().unwrap().morph_weights, [0.0, 0.0, 0.5]);
        let (mut scene, _, id) = face(&["jawOpen", "mouthFunnel", "mouthSmile_L"]);
        assert!(mouth.apply(&mut scene, id));
        let weights = &scene[id].as_mesh().unwrap().morph_weights;
        assert!(weights[0] > 0.2 && weights[1] > 0.3 && weights[2] == 0.0);
        let (mut scene, _, id) = face(&["smile"]);
        assert!(!mouth.apply(&mut scene, id));
        assert!(scene.set_shape(id, "Smile", 0.3) && !scene.set_shape(id, "frown", 0.3));
    }

    #[test]
    fn people_blink_every_few_seconds() {
        let times: Vec<f32> = (0..6000).map(|i| i as f32 / 100.0).collect();
        let closed = times.iter().filter(|t| blink(**t, 4) > 0.5).count() as f32 / 6000.0;
        assert!((0.015..0.08).contains(&closed), "{closed}");
        let starts = times
            .windows(2)
            .filter(|w| blink(w[0], 4) <= 0.5 && blink(w[1], 4) > 0.5);
        assert!((12..=26).contains(&starts.count()));
        assert!(times.iter().any(|t| blink(*t, 4) > 0.98));
        assert!(
            times
                .iter()
                .any(|t| (blink(*t, 4) - blink(*t, 5)).abs() > 0.5)
        );
    }
}
