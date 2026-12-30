# Path tracing for `fframes::three_d`

Status: in progress. The milestone table at the end says what is done.

## 1. Goal

Photorealistic 3D in fframes, without another program: the same `Scene`, `Camera` and
`Material`, rendered by tracing light instead of rasterizing.

"As good as or better than Blender" means these measurable things, on the reference scenes of
this crate and on the same computer. It does **not** mean modelling, sculpting, or cloth, smoke
and fluid simulation. Those stay in Blender or in glTF files made with it.

| ID | Target | How it is measured |
| --- | --- | --- |
| G1 | The same light as Cycles | Mean of the image within 2 %, and 95 % of the 8 × 8 pixel blocks within 5 %, of a converged Cycles render |
| G2 | Faster than Cycles for video | Time per finished 1080p frame at the same remaining error, scene update included: at most half of Cycles on Metal |
| G3 | No flicker | On a still scene with a moving camera, the error between consecutive reprojected frames is not above that of Cycles with OIDN at the same time budget |
| G4 | One source of truth | A scene needs no second description. The rasterizer stays the fast preview, and switching is one call |
| G5 | Reproducible | The same input gives the same bytes on the same device; the CPU and the GPU agree within noise |

G2 is plausible because a frame of a video starts with everything loaded: Cycles from the
command line pays for its scene synchronization, kernels and denoiser on each frame. It is a
target, not yet a result.

## 2. Findings that shape the design

Measured on an Apple M3 Pro (18 GPU cores), macOS 26.7, wgpu 30.0.2:

- `wgpu::Features::EXPERIMENTAL_RAY_QUERY` works on Metal. A diffuse path tracer with 8 bounces
  over 501,276 triangles does 64 samples per pixel at 1080p in 0.38 s, 680 million rays/s.
- Building the acceleration structure for these triangles takes 20 to 27 ms, so animated
  meshes can be rebuilt on each frame.
- naga writes invalid Metal code for a `ray_query` variable that is declared in a loop. Declare
  it at the top of a function, and call the function in the loop.
- wgpu cannot refit an acceleration structure yet (`update_mode: Build` only).

## 3. Requirements

- R1. `Renderer::path_traced(PathTracing { samples, bounces, clamp, seed })` switches the
  renderer. Without the call nothing changes, and the raster tests stay green.
- R2. Units are those of the crate: a sun of intensity π lights a white surface to 1. Ambient
  and hemisphere lights become a sky, so corners get natural occlusion.
- R3. Every material conserves energy: a white material in a white room is invisible.
- R4. Any emissive mesh is a light. Suns have an angular size, lamps a radius.
- R5. `render_linear` returns linear HDR pixels, for tests and for compositing.
- R6. Without a GPU with ray queries, the CPU renders the same picture, slower.
- R7. What the tracer does not support yet is listed in the documentation of `PathTracing`.

## 4. Design

```
Scene ──build_world──► World (triangles, materials, lights)       shared with the rasterizer
                         │
                         ├─► trace::cpu   BVH + integrator in Rust   the reference
                         └─► trace::gpu   ray queries + the same integrator in WGSL
                                   │
                         linear HDR + albedo, normal, depth, motion
                                   │
                              denoiser ─► bloom ─► tone mapping ─► image      shared
```

- **Two implementations on purpose.** The crate already works this way: the CPU rasterizer
  checks the GPU one. The CPU tracer can be unit tested part by part, which a shader cannot,
  and is the fallback of R6.
- **Integrator.** Unidirectional path tracing with next event estimation, multiple importance
  sampling and Russian roulette. This is what Cycles does, so G1 is a fair comparison.
  Photons only bring the light of suns, bulbs and spots through clear glass and water, which
  paths hardly ever find: 262,144 of them for every 16 samples, in a hash grid.
- **Material model.** GGX with visible normal sampling, exact dielectric Fresnel, energy
  compensation for multiple scattering, and albedo scaling between layers: coat over
  specular over diffuse. The same construction as Blender's Principled BSDF.
- **Lights.** Alias tables over emissive triangles by power, and over the texels of the
  environment by radiance.
- **Denoising.** Intel Open Image Denoise has Metal support, an Apache license, and takes
  albedo and normals. It is a C++ library, so it is loaded at run time when
  `scripts/install-oidn.sh` has installed it. Without it the grain stays. `TracedShot` filters
  over time after it.

### Choices that were rejected

- *Embed Cycles.* Apache licensed and complete, but a very large C++ dependency with its own
  scene model, and it would break the single-binary builds of fframes.
- *Metal directly.* Faster to a first result, but it drops Linux and Windows, which the project
  supports through wgpu.
- *Own BVH traversal in a compute shader.* Works everywhere, but leaves the ray tracing
  hardware unused. It stays a fallback idea for GPUs without ray queries.

## 5. Tests

Written before the code of each part.

1. **Math**: a BSDF integrates to at most 1, its density integrates to 1, samples follow the
   density. BVH hits equal brute force. Light samples follow their density.
2. **Closed forms**: a diffuse plane in the sun is `albedo / π · E · cos θ`. A closed room that
   emits `e` with albedo `a` has the radiance `e / (1 − a)`. A white object in a white room
   disappears.
3. **Cycles**: the test scenes are exported from Rust, `tests/reference/cycles.py` renders them
   with Blender, and the linear results are committed. `cargo test` does not need Blender.
4. **CPU against GPU**, as `tests/gpu.rs` does for the rasterizer.
5. **Speed and flicker** (G2, G3): benchmarks, run by hand, with the numbers in this file.

## 6. Milestones

Each one ends with its tests green and a picture to look at.

| | Content | Done when | Status |
| --- | --- | --- | --- |
| M0 | Reference harness: scene export, Cycles script, block metric | Cycles against itself with other seeds passes G1 | Done: 0.02 % and 0.9 % |
| M1 | CPU tracer: BVH, diffuse, metal, plastic, coat, sun, lamps, emissive meshes, environment, textures, opacity | Math and closed form tests, G1 on 4 scenes | Done, see below |
| M2 | GPU tracer with ray queries, instancing without copies, scene cache | Equals the CPU within noise, 1080p at 64 samples below 1 s | Works. Equal to the CPU; 0.7 to 3.0 s. Large copies share their triangles, see below. Nothing is cached between frames |
| M3 | Clean images: low discrepancy samples, adaptive sampling, OIDN, temporal filter | G2 and G3 on the M1 scenes | Done, except adaptive sampling. G3 is met; G2 in time, see below |
| M4 | Glass (clear, rough, tinted), thin glass, subsurface scattering, sheen, anisotropy, glTF material extensions | G1 on a glass, a skin and a cloth scene | Done, see below. Left out: anisotropy, and `KHR_materials_sheen` in glTF files (set `sheen` in code) |
| M5 | Lens depth of field, motion blur through the shutter, shadow catcher, particles, fog | Raster features work, G1 on 2 scenes | Done, see below. Fog is that of the rasterizer, without beams of light, which are part of M6 |
| M6 | Volumes, water with waves, clear caustics, hair and feathers | G1 on a fog, a water and a hair scene | Volumes (`Air`, scene `beams`: an even density in a box), water and caustics (scene `water`) are done, and hair (scene `fur`; feathers are made of strands) |
| M7 | Command line and preview (progressive), documentation, example film | An example film renders with one command | Done: `just render path-tracing`. Left out: a Skia layer without read back. It would save a few of the milliseconds of a frame that takes seconds |

### Quick pictures

A path traced frame takes seconds, so the pictures follow `fframes_media::quality`. The command line
and the player set it, and `src/render/plan.rs` makes something of it.

| Who asks | Size | Samples | Neighbors of a shot |
| --- | --- | --- | --- |
| `render`, `frame` | full | those of the video, or `--samples` | yes |
| `render --draft` | half of the draft | 16 | yes |
| `strip`, `onion`, `svg` | half | 16 | no |
| `inspect` | a twentieth | 1 | no |
| player, while it plays | a quarter | 4 | no |
| player, paused | half, then full | 8, 16, 64, ... up to those of the video | no |

Each step of the player starts from nothing and takes four times as long as the one before, so all
of them together take a third longer than the last one alone. When the player moves on, the step
ends after the samples that the GPU works on, about 60 ms.

### Results of G1

`cargo test --release -p fframes_three_d --test cycles -- --nocapture`, against Blender 5.3.1 with
8192 samples:

| Scene | Mean of the picture | 95 % of the blocks |
| --- | --- | --- |
| room (lamp, bounces, metal, plastic) | 0.13 % | 1.8 % |
| studio (softboxes, car paint) | 0.21 % | 2.1 % |
| sunlight (sun and sky) | 0.06 % | 0.4 % |
| bulbs (roughness 0.2 to 1) | 0.58 % | 1.5 % |
| glass (clear, frosted, water, tinted) | 0.23 % | 1.8 % |
| skin (skin, wax, a glossy solid, light from behind) | 0.18 % | 2.8 % |
| cloth (velvet, matte cloth) | 0.23 % | 1.4 % |
| lens (lens blur and motion blur) | 0.03 % | 0.5 % |
| sparks (particles that light a floor) | 0.19 % | 1.1 % |
| catcher (shadows on paper) | 0.01 % | 0.2 % |
| beams (dusty air, a sun through a hole, a lamp) | 1.03 % | 3.0 % |
| water (a pool with waves, light patterns, a glass ball) | 0.14 % | 1.9 % |
| fur (9000 long hairs in the sun) | 0.05 % | 2.4 % |
| brushed (marks in several directions) | 2.9 % | 5.8 % |
| films (oil, oxides on metal, coated glass) | 0.03 % | 1.8 % |
| rainbow (a prism and a ball that split light) | 0.09 % | 4.7 % |
| smoke (a cloud, a dark plume and a fire) | 0.03 % | 0.3 % |

The last four rows are of the GPU. Brushed metal is brighter here on purpose: Blender loses up to
15 % of its light. With the energy term of Blender the difference is 0.10 % and 0.9 %. With `--features gpu` the other scenes run there too, in the order of the table: 0.15 %, 0.20 %,
0.05 %, 0.59 %, 0.21 %, 0.18 %, 0.23 %, 0.04 %, 0.20 %, 0.01 %, 1.03 %, 0.15 % and 0.06 % for the mean, and 1.0 %, 2.0 %,
0.4 %, 1.1 %, 1.5 %, 3.0 %, 1.2 %, 0.3 %, 0.6 %, 0.1 %, 1.7 %, 1.7 % and 2.0 % for the blocks. The CPU and the GPU take the same random
numbers, and `tests/path_tracing_gpu.rs` finds a difference of 0.001 % between them.

Light that meets glass with `dispersion` gets one wavelength for the rest of its way, and the three
colors of that wavelength as its weight. Some of them are negative, because no screen shows such
pure colors. The sum over many paths is right. A film is computed for all wavelengths at once: the
colors of its reflection are a sum of a few waves of its thickness (Belcour 2017).

Skin follows `RANDOM_WALK` of Cycles: light bends on its way in, wanders under the surface and
leaves in all directions. As in Cycles, a surface comes out a little darker than its
color: 0.76, 0.44, 0.16 for 0.8, 0.5, 0.2.

Motion blur is the mean of moments, 32 in the scene `lens`. They share the samples.

### Results of G2

1080p, 64 samples, M3 Pro. The times are those of a frame of a film: Cycles keeps its data
between frames (`use_persistent_data`), fframes includes everything. Both use Open Image Denoise
2 with albedo and normals. The error is relative to 4096 samples, at 960 x 540. `speed` in
`tests/cycles.rs` and `tests/reference/race.py` measure it, one run each.

| Scene | fframes | Cycles | Error of fframes | Error of Cycles | Before denoising |
| --- | --- | --- | --- | --- | --- |
| room | 3.9 s | 9.2 s | 0.029 | 0.027 | 0.216 and 0.206 |
| studio | 2.1 s | 5.1 s | 0.015 | 0.012 | 0.075 and 0.060 |
| sunlight | 1.4 s | 4.9 s | 0.008 | 0.008 | 0.040 and 0.047 |
| bulbs | 1.8 s | 4.4 s | 0.010 | 0.010 | 0.044 and 0.047 |
| glass | 2.9 s | 6.7 s | 0.017 | 0.016 | 0.079 and 0.076 |
| skin | 4.9 s | 6.9 s | 0.026 | 0.028 | 0.168 and 0.188 |
| cloth | 1.8 s | 4.3 s | 0.004 | 0.005 | 0.010 and 0.011 |
| lens (32 moments) | 1.8 s | 4.3 s | 0.010 | 0.010 | 0.046 and 0.052 |
| sparks | 2.3 s | 5.7 s | 0.007 | 0.008 | 0.046 and 0.066 |
| catcher | 1.9 s | 6.9 s | 0.005 | 0.004 | 0.007 and 0.009 |
| beams | 5.6 s | 17.8 s | 0.018 | 0.020 | 0.128 and 0.139 |
| water | 4.2 s | 7.8 s | 0.042 | 0.139 | 0.052 and 0.616 |
| fur | 7.9 s | 9.2 s | 0.059 | 0.060 | 0.191 and 0.186 |

Most frames take less than half the time of Cycles. Water takes 54 % with a third of the error,
and fur 86 %. Skin takes 70 %: the walk under
the surface needs many short rays. Two ideas made it slower, by a fifth or more: to let pixels
start their next sample while others still walk, and an acceleration structure with only the
meshes that have light under their surface.
In the studio Cycles still gets more out of
each sample, so at the same error the lead there is below 2.

### Results of G3

Flicker is the difference between two renders of one moment with other random numbers, divided by
the square root of 2. `flicker` in `tests/cycles.rs` measures it with a moving camera.

| Scene | One by one | `TracedShot` | Cycles |
| --- | --- | --- | --- |
| room | 0.011 | 0.006 | 0.010 |
| studio | 0.011 | 0.008 | 0.009 |
| sunlight | 0.005 | 0.003 | 0.005 |
| bulbs | 0.006 | 0.004 | 0.006 |
| glass | 0.011 | 0.008 | 0.009 |
| skin | 0.012 | 0.008 | 0.012 |
| cloth | 0.003 | 0.002 | 0.003 |
| lens | 0.006 | 0.004 | 0.005 |
| sparks | 0.004 | 0.003 | 0.004 |
| catcher | 0.003 | 0.003 | 0.004 |
| beams | 0.005 | 0.003 | 0.010 |
| water | 0.041 | 0.033 | 0.044 |
| fur | 0.038 | 0.033 | 0.030 |

G3 is missed for fur: hairs are thinner than a pixel, so the shot cannot follow them. More samples
help.

`TracedShot` takes the mean over up to five frames along the surfaces. What moves over a surface,
such as a reflection, only mixes where it looks the same, and flickers as before.

M4 and M6 hold the most work and the most risk, hair above all.

### After M7: what Blender has and fframes had not

Each part has its tests first, and where Blender has the same thing it is the reference.

| Part | Check | Status |
| --- | --- | --- |
| AgX colors, `ToneMapping::AgX` | `agx_is_that_of_blender`: 0.0023 mean difference in sRGB values, 0.08 at most | Done |
| Sky and sun, `Daylight` | `the_sky_is_that_of_blender`, multiple scattering of Blender 5.3: 15 %, 10 % and 7 % of the light is at another place or of another color with the sun 3, 20 and 60 degrees high | Done |
| Brushed metal (`anisotropy`), thin films (`film`, `Material::bubble`), rainbows (`dispersion`) | G1, and `thin_film.rs` against the sum of all waves | Done, see the scenes brushed, films and rainbow |
| Maps for eleven numbers of a material (`value_map`), bumps, patterns (`noise`, `Texture::bake`, `Geometry::unwrapped`), the glTF extensions with their textures | `maps_multiply_the_numbers_of_a_material`, `bumps_bend_the_normals`, `baked_patterns_are_at_their_places` | Done |
| Adaptive sampling (`noise`, `PathTracing::until_clean`) | `clean_blocks_stop_early`, and less time for the same error | Done, opt-in, see below |
| Copies share their triangles on the GPU: `Node::instanced`, and nodes with the same `Arc<Geometry>` | `copies_that_share_triangles_look_the_same`, and `a_forest_fits_into_the_memory`: 200 million triangles, three frames in 1.8 s | Done. The CPU still copies them |
| `Geometry::subdivide` (Loop), `tessellate` and `displace` | Closed forms in `surface.rs`: the limit surface, volumes, heights and slopes, no holes | Done |
| Smoke, clouds and fire: `Scene::smoke`, `Smoke::{new, with_heat, cloud, plume, fire}` | G1, `light_gets_through_as_beer_says`, `fire_shines_for_each_meter`, `a_white_cloud_vanishes_in_a_white_sky`, `smoke_throws_a_shadow_and_fire_lights_the_floor` | Done, see the scene smoke |

### People and animals

| Part | Check |
| --- | --- |
| `Groom`: hair and fur on the triangles of a body, so it follows skeletons and shapes; root and tip colors, painting, trimming, lag and wind | `hairs_follow_the_body`, `hairs_of_a_skeleton_bend_with_it`, `tips_stay_behind_and_keep_their_length` |
| `Material::face`, `noise::pores`, `Material::wrinkles` that a shape makes deep | `wrinkles_come_with_their_shape` |
| `Eye` with a cornea | By eye |
| `LipSync` from a recording (linear prediction, the size of the throat is estimated) or from timed sounds, `Mouth::apply`, `blink` | `vowels_are_heard_for_all_voices` with artificial voices. Of three voices of macOS, the Japanese one gets 5 of 5 vowels right, the American one 4 and the British one 3 |
| Characters of VRM 0.x and 1.0: toon materials with outlines, bones with common names, expressions with all their effects, eyes that look at things, bones that follow others, hair that swings around all kinds of colliders. Motions from `.vrma` files for all of them. Not the flags for first-person cameras and the draft for limits of springs | `tests/vrm.rs`, `vrm_expressions_become_shapes`, `bones_of_vrm_follow_others`, `shape_names_of_primitives_and_with_the_name_of_their_mesh_are_found`; by eye with four characters and six motions |
| Anime surfaces (`Toon`), the same in all four renderers. Outlines are meshes that only the camera sees. A lamp gives two colors with an edge, its shadows show the color of the shade, and the light from all around is even | `tests/toon.rs` |
| `Scene::reach`, `Scene::look_at`, `Feet` | `a_leg_reaches_its_target_and_keeps_its_foot_straight`, `feet_that_stand_do_not_slide` |

### Shots from Blender

`blender/export.py` writes a folder, and `BlenderShot` plays it. glTF has the models, the skeletons,
the materials and what moves as a whole, also rigid bodies. Files of our own have what glTF cannot
say: meshes that a simulation or a modifier bends, for each frame; grids of smoke; the matrices of
copies; lamps in watts, also area lamps; the camera with shift and focus; the world as a panorama;
and the numbers of the Principled BSDF that glTF has not. They read only the frame that is needed.

| Shot | Mean of the picture | 95 % of the blocks |
| --- | --- | --- |
| `tests/reference/blender` (skeleton, shape keys, modifier, geometry nodes, collections, fire from a file, baked nodes, hair), 2 frames | 0.7 % | 2.9 % |
| cloth, liquid, smoke, rigid bodies, particles, text, glass, skin, velvet, world with nodes, 3 frames | 1.0 % | 4.1 % |

The script bakes materials that are made of nodes into images, for each object on its own: color,
light, gloss, metal, glass, opacity and bumps. Other inputs become the mean of their nodes. A scene
with rust, bumps, glass bands and glowing coal is within 0.6 % in the mean.

Hair curves and particle hair come with the colors of the Principled Hair BSDF. Liquids know how
fast they flow, so motion blur works on them too.

Left out, and printed by the script: shaders other than the Principled BSDF, nodes on liquids, the spread of area lamps,
looks and curves of the view, panorama cameras.

Smoke is a grid of densities. Light goes as if each block of 8 x 8 x 8 cells were as thick as its
thickest cell, and at each stop a dice tells whether something is there (delta tracking), so no
step is too long and no detail gets lost. Shadow rays count the part that gets through at each stop
(ratio tracking). Both are right in the mean. A path may meet smoke 64 times more than surfaces,
because clouds are bright only then. The picture of the scene smoke with 8192 samples takes 13 s,
and Blender takes 34 s for it.

Adaptive sampling looks at the grain of each block of 8 x 8 pixels after 32 samples and then after
every 16. A block stops when it and the eight around it are clean. At 1280 x 720 with the denoiser
(`adaptive` in `tests/cycles.rs`):

| Scene | 256 samples | up to 256, `noise` 0.04 | up to 512, `noise` 0.04 |
| --- | --- | --- | --- |
| films | 6.2 s, error 0.0102 | 3.7 s, 0.0104 | 5.1 s, 0.0099 |
| studio | 3.3 s, 0.0110 | 2.3 s, 0.0112 | 2.9 s, 0.0109 |
| sunlight | 1.9 s, 0.0047 | 0.8 s, 0.0060 | 0.9 s, 0.0060 |
| room | 6.9 s, 0.0248 | 6.5 s, 0.0248 | 9.4 s, 0.0246 |

It helps where a part of the picture is grainy. In the room everything is.

## 7. Risks

| Risk | Answer |
| --- | --- |
| wgpu ray queries are experimental and may break | Versions are pinned, the CPU tracer checks them, and the shader keeps all ray calls in one function |
| Long dispatches block the screen or time out | Samples are split over many short dispatches |
| Textures: Metal through wgpu limits bindings | Solved: all images are in one storage buffer, filtered in the shader |
| Denoised video flickers | Temporal filter with motion vectors, G3 as a gate |
| The upstream project makes its own tracer public | The API is one method on `Renderer`; the back end can be swapped |
