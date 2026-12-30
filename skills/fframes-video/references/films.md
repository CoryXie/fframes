# Films with actors

For stories with people: a set, characters who walk, sit, take things and talk to each other, shots,
subtitles. Everything is in `fframes::three_d` (features `3d` and `wgpu`). You write who does what from
when on, and `Play` does the rest: steps, knees, hands, eyes, mouths, hair, cameras.

## What you need from the user

- The story, and who is in it. Agree on the lines before you make voices.
- **Characters** as `.vrm` files (VRoid Studio and others). Read their license:
  `model.about("licenseUrl")`, `model.about("commercialUsage")`. Load one and look at it first: base models
  may have no clothes.
- **Voices**: one WAV file for each line. fframes does not make speech. Ask which voices to use. The times
  of the sounds that AivisSpeech and VOICEVOX return make exact mouths, but they are not necessary.
- A font with the letters of the subtitles, for Japanese a Japanese one.

## The way

1. **Set.** Build it from solids (see `3d.md`), with +Z open to the audience: a floor, a back wall, side
   walls, what the story needs. Meters. Name all nodes. Things that people take are nodes of their own. Print
   `scene.findings()` and correct the set until only what you want is left.
2. **Look.** `.drawn(&Drawing::default())` for anime. Then the lights.
3. **Script.** Put the actors on their marks and write down what they do. Each call returns when it is done.
4. **Review.** Print `film.review()`. Correct everything that it says.
5. **Look at it.** One picture for each shot, and one in the middle of each move. The review does not see
   whether it is beautiful, or a hand goes through a skirt.
6. Render, and check the sound (`audio.md`).

## A whole film

```rust
use fframes::three_d::*;

fn room() -> Result<Scene, SolidError> {
    let mut s = Scene::new().background(Background::Color(Rgb::hex(0xf6e7c8)));
    let is = |color: u32, pattern| Material::standard(color).pattern(pattern);
    let mut add = |name: &str, g: Geometry, m: Material, at: Vec3| {
        s.add(Node::mesh(g, m).with_position(at).named(name))
    };
    add("floor", Geometry::cuboid(6.0, 0.1, 5.0), is(0xb9bd7c, Pattern::Straw), vec3(0.0, -0.05, 0.0));
    add("back wall", Geometry::cuboid(6.0, 2.6, 0.1), is(0xd9cdae, Pattern::Plaster), vec3(0.0, 1.3, -2.55));
    add("table top", Geometry::cuboid(0.9, 0.04, 0.6), is(0x8b4f2a, Pattern::Wood), vec3(0.0, 0.33, 0.0));
    for (x, z) in [(-0.38, -0.23), (0.38, -0.23), (-0.38, 0.23), (0.38, 0.23)] {
        add("table leg", Geometry::cuboid(0.05, 0.31, 0.05), is(0x8b4f2a, Pattern::Wood), vec3(x, 0.155, z));
    }
    for (name, x) in [("left cushion", -0.85), ("right cushion", 0.85)] {
        add(name, Geometry::rounded_box(0.5, 0.08, 0.5, 0.035, 4), is(0xa83a45, Pattern::Cloth), vec3(x, 0.04, 0.0));
    }
    let inside = Solid::new(&Geometry::cylinder(0.033, 0.027, 0.07, 40))?.translate(0.0, 0.006, 0.0);
    let cup = Solid::new(&Geometry::cylinder(0.038, 0.03, 0.07, 40))?.cut(&inside);
    let cup = cup.paint(Material::standard(0xe9e2d0)).translate(-0.25, 0.385, 0.1).add_to(&mut s, None);
    s[cup].name = Some("cup".into());
    Ok(s)
}

fn film(line: impl Fn(&str, &str) -> Line, girl: Model, boy: Model) -> Result<Film, Box<dyn std::error::Error>> {
    let set = room()?;
    for finding in set.findings() {
        eprintln!("set: {finding}");
    }
    let mut set = set.drawn(&Drawing::default());
    set.add(Node::light(Light::ambient(0xffeedd, 0.94)));
    set.add(Node::light(Light::directional(0xfff0d8, 1.95, vec3(-1.1, 1.25, 2.2))));
    let cup = set.find("cup").ok_or("no cup")?;
    let table = vec3(0.0, 0.0, 0.0);

    let mut play = Play::new(set);
    // The mark, and where they look
    let aoi = play.cast("Aoi", girl, vec3(-2.2, 0.0, 1.4), vec3(0.0, 0.0, 1.0))?;
    let ren = play.cast("Ren", boy, vec3(1.6, 0.0, 0.9), vec3(0.0, 0.0, 1.0))?;
    play.feel(aoi, 0.2, "happy", 0.35);
    play.gesture(aoi, 0.4, Gesture::Wave);
    let t = play.say(aoi, 0.8, &line("こんにちは、れんさん。", "l0.wav"));
    play.gesture(ren, t - 0.8, Gesture::Bow);
    let t = play.say(ren, t + 0.4, &line("どうぞ、座ってください。", "l1.wav"));
    // Both at the same time: the later end counts.
    let a = play.kneel(aoi, t, vec3(-0.85, 0.08, 0.0), table);
    let b = play.kneel(ren, t + 0.4, vec3(0.85, 0.08, 0.0), table);
    let t = play.take(aoi, a.max(b) + 0.3, Hand::Right, cup);
    let t = play.say(aoi, t, &line("いただきます。", "l2.wav"));
    let t = play.sip(aoi, t + 0.2, Hand::Right);
    let t = play.put(aoi, t + 0.3, Hand::Right, vec3(-0.25, 0.35, 0.1));
    play.direct(); // cuts by who speaks and who moves

    let film = play.ready(t + 1.5);
    for flaw in film.review() {
        eprintln!("{flaw}");
    }
    Ok(film)
}
```

In the video, `film` is made once in the constructor:

```rust
let renderer = Renderer::new(1920, 1080).tone_mapping(ToneMapping::Linear)
    .path_traced(PathTracing::samples(24)); // without this line: quick, softer shadows, for drafts

// in render_frame
let (scene, camera) = self.film.at(frame.seconds());
let image = self.renderer.render(&scene, &camera);
let subtitle = self.film.subtitle(frame.seconds()); // name and text
```

Before the media is loaded, write the voices into a folder: `std::fs::write("sound/voice.wav", film.wav())`,
and place `AudioTrack::new("voice.wav", Second(0.)..Eof).voice()`, with music below that has
`.duck_under_voice()`. `film.seconds()` is the length, and `film.vtt()` the subtitle file for players.

## What actors can do

| Call | What |
| --- | --- |
| `cast(name, model, mark, toward)` | an actor on its first mark |
| `walk(who, t, &[place, ..])`, `walk_at(.., speed)` | over these places, around tables. It stands up first |
| `turn(who, t, toward)` | on the spot |
| `sit(who, t, seat, toward)` | goes to a chair. `seat` is the middle of its upper side |
| `kneel(who, t, cushion, toward)` | goes to a cushion or a place on the floor |
| `stand(who, t)` | up again |
| `look(who, t, Look::Role(other))` | also `At(place)`, `Ahead`, `Camera` |
| `gesture(who, t, Gesture::Nod)` | `Shake`, `Tilt`, `Bow`, `Wave`, `Point(place)`, `Think` |
| `take(who, t, hand, node)`, `put(who, t, hand, place)` | within an arm's length. `place` is where it stands |
| `sip(who, t, hand)`, `bring(who, t, hand, Place::Mouth)` | with the thing in the hand |
| `feel(who, t, "happy", 0.4)` | the mood from then on: `sad`, `angry`, `surprised`, `relaxed` |
| `perform(who, t, &motion)` | a `.vrma` motion on top |
| `say(who, t, &line)`, `say_to(who, None, ..)`, `narrate(t, &line)` | all others look at the speaker and nod |

`Line::from_wav(text, bytes)?` hears the vowels. `.sounds([("ko", 0.0, 0.1), ..])` with known times is
more exact.

Shots: `cut(t, Shot::Wide)`, `Two(a, b)`, `Medium(a)`, `Close(a)`, `Over(a, b)` from behind a to the face of
b, and `Fixed(camera)`. They find a free line to the faces, stay on the side of the audience
(`Play::front`), and follow someone who moves. `direct()` makes all cuts, and keeps yours. Call it last.

## What makes it good

- Begin a move before the last line ends: `t - 0.5`. Only waiting for each other looks like a machine.
- Someone always does something small: a look away, a nod, a hand to the cup. The review says when
  nothing happens for 3 s.
- Moods of 0.3 to 0.5. More is a mask.
- Close shots for what someone feels, wide ones for where they go. Not longer than 5 s without a reason.
- Cups and books on the side of the hand that takes them, 25 to 45 cm before the body.
- Things that fall, roll or get knocked over: `Falling` from `3d.md`, applied to the scene of `film.at`.

## Limits

- Feet stay on flat ground. Stairs, lying down, hugging and dancing need `.vrma` motions.
- Hands hold things from the side, upright. Two hands on one thing do not work yet.
- Close faces are those of the model: it needs expressions and vowels. Without them, no mouth moves.
