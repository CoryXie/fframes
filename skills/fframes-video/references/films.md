# Films with actors

For stories with people: a set, characters who walk, sit, take things and talk to each other, shots,
subtitles. Everything is in `fframes::three_d` (features `3d` and `wgpu`). You write who does what from
when on, and `Play` does the rest: steps, knees, hands, eyes, mouths, hair, cameras.

Start with `cargo fframes new my-film --fframes-path <checkout>` when you work with a checkout of
fframes: it writes the dependencies. Add the features `3d` and `wgpu` to `fframes` in `Cargo.toml` yourself.

## What you need from the user

- The story, and who is in it. Agree on the lines before you make voices.
- **Characters** as `.vrm` files (VRoid Studio and others). Read their license:
  `model.about("licenseUrl")`, `model.about("commercialUsage")`, and `model.about("creditNotation")`. With
  `required`, write the name of the author into the credits. Load one and look at it first: base models
  may have no clothes.
- **Voices**, see below: a free engine on this computer for Japanese, or one WAV file for each line from
  anywhere. Ask which voices to use.
- A font with the letters of the subtitles, for Japanese a Japanese one. macOS has Hiragino Sans.

## The way

1. **Set.** Build it from solids (see `3d.md`), with +Z open to the audience: a floor, a back wall, side
   walls, what the story needs. Meters. Name all nodes. Things that people take are nodes of their own. Print
   `scene.findings()` and correct the set until only what you want is left.
2. **Look.** `.drawn(&Drawing::default())` for anime. Then the lights.
3. **Script.** Put the actors on their marks and write down what they do. Each call returns when it is done.
4. **Review.** Print `film.review()`. Correct what it says, or know why it is right as it is.
5. **Look at it.** The review says when faces are hidden or not in the picture, when someone sits down,
   waves or takes something where the camera does not look, when hands do not reach or go through a body,
   when someone stands in the air, when a shot is too long, jumps or shows only backs, and more.
   `film.review_pictures(&small)` with `Renderer::new(320, 180)` finds pictures that are too dark, too
   bright or flat, and faces that have the color of the wall. Neither knows whether it is beautiful. So look
   at one picture of each shot, and at a strip of each move.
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
    let set = room()?; // `film.review()` has the findings of the set, too
    let mut set = set.drawn(&Drawing::default());
    set.add(Node::light(Light::ambient(0xffeedd, 0.94)));
    // The box that shadows fall in. Without `with_shadow` there are none.
    let bounds = Some(Aabb { min: vec3(-3.0, -0.1, -2.6), max: vec3(3.0, 2.6, 2.5) });
    let shadow = Shadow { map_size: 4096, bounds, ..Shadow::default() };
    set.add(Node::light(Light::directional(0xfff0d8, 1.95, vec3(-1.1, 1.25, 2.2)).with_shadow(shadow)));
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
let renderer = Renderer::new(1920, 1080).tone_mapping(ToneMapping::Linear);

// in render_frame
let (scene, camera) = self.film.at(frame.seconds());
let image = self.renderer.render(&scene, &camera);
let subtitle = self.film.subtitle(frame.seconds()); // an Option with name, text, start and end
```

This is good enough for the finished anime film, and takes about 20 ms for a picture on a laptop.
`.path_traced(PathTracing::samples(24))` gives sharper shadows for a hundred times the time: for stills.

The order in `main`: build the film, `std::fs::write("sound/voice.wav", film.wav())`, read the folder
`sound` with `MediaDirectory::read_folder` (see `audio.md`), then make the video with both. Place `AudioTrack::new("voice.wav", Second(0.)..Eof).voice()`, with music below that has
`.duck_under_voice()`. In `main`, `cli::parse::<cli::NoArgs>()` reads the arguments before all that.
`film.seconds()` is the length, and `film.vtt()` the subtitle file for players.

### More than one place

Each place is a `Play` with its own set, and a `Film`. The video has them one after the other:

```rust
// The second place begins on a whole picture.
let cut = (self.first.seconds() * 24.0).round() / 24.0;
let (film, t) = if now < cut - 1e-3 { (&self.first, now) } else { (&self.second, now - cut) };
// and in `audio`, a WAV file for each
AudioTrack::new("first.wav", Second(0.)..Second(cut)).voice(),
AudioTrack::new("second.wav", Second(cut)..Eof).voice(),
```

`play.begin(t)` lets a film begin at a later time of its play: someone sleeps, sits or walks already in the
first picture. The calls keep their times, and those of the `Film` count from `t`.

```rust
let asleep = play.lie(aoi, 0.0, bed, pillow);
play.sleep(aoi, asleep, asleep + 4.0);
play.begin(asleep + 0.5);
```

## Voices

`Voices` asks a speech engine on this computer that has the interface of VOICEVOX. AivisSpeech is free,
sounds natural, and its voices have feelings. Start it first, for this computer only:
`AivisSpeech-Engine/run --host 127.0.0.1 --port 10101`.

```rust
let voices = Voices::new("127.0.0.1:10101", "sound/voices"); // each line is made once and kept here
for (name, _) in voices.list()? {
    println!("{name}"); // name/style
}
let aoi = voices.find("まお/ノーマル")?;
let glad = voices.find("まお/あまあま")?.speed(1.05).lively(1.2);
let t = play.say(role, 0.8, &aoi.say("お待たせしました。")?);
```

Take another style of the same voice for another mood, and voices that are far apart for two people. Keep
the folder: with it the film can be made again without the engine. The voices have their own licenses, which
the engine shows. For other languages make WAV files with any engine: `Line::from_wav(text, &bytes)?`.

## What actors can do

| Call | What |
| --- | --- |
| `cast(name, model, mark, toward)` | an actor on its first mark |
| `walk(who, t, &[place, ..])`, `walk_at(.., speed)` | over these places, around tables. It stands up first |
| `run(who, t, &[place, ..])`, `run_at(.., speed)` | about 3 m/s, for 2 m or more. It takes stairs on the way in fast steps, and runs on |
| `turn(who, t, toward)` | on the spot |
| `sit(who, t, seat, toward)` | goes to a chair. `seat` is the middle of its upper side |
| `kneel(who, t, cushion, toward)` | goes to a cushion or a place on the floor |
| `sit_on_ground(who, t, place, toward)` | with the legs to the front |
| `lie(who, t, middle, pillow)`, `sleep(who, t, until)` | on a bed or a futon: places on its upper side. `sleep` closes the eyes |
| `roll(who, t, Lying::Left)` | onto a side, the `Front` or the `Back`, while someone lies |
| `stand(who, t)` | up again, from all of these |
| `crawl(who, t, &[place, ..])` | on hands and knees, 0.5 m/s, and stays on its knees at the end |
| `climb(who, t, &ladder)` | up a `Ladder`, or down when it is above |
| `scramble(who, t, top)` | up a tree, a rock or a wall without a ladder, or down when `top` is below |
| `jump(who, t, place)` | with both feet: onto a box, over a puddle, down from a wall, or on the spot |
| `leap(who, t, edge, place)` | runs to the edge and leaps up to 3.5 m: a brook, a gap between roofs |
| `dive(who, t, place)`, `jump_in(who, t, place)` | from a pier or a rock into the water, hands or feet first |
| `trick(who, t, Trick::Cartwheel(Hand::Left))` | also `Roll`, `Handstand(seconds)`, `Somersault`, `Backflip`, `DoubleBackflip`, `Spin`, `Twist`, `DoubleTwist` |
| `exercise(who, t, &bar, Exercise::PullUps(3))` | on a `Bar`, also `Swings(n)`, `Giants(n)` (all around the bar) and `BackHipCircle` |
| `leapfrog(a, below, t)` | a runs up and goes over the back of the other one |
| `piggyback(a, rider, t, &[place, ..])` | a carries the rider on the back over these places |
| `lift(a, b, t, Lift::Around(1))` | a lifts b at the waist and swings them around. Also `High(seconds)`, `Toss(n)`: into the air and caught, and `Flip`: b does a somersault out of the throw and lands on both feet |
| `on_shoulders(a, b, t, &[place, ..])` | b climbs on the shoulders of a, stands there while a walks over these places, and climbs down |
| `tower(a, b, c, t, &[place, ..])` | the same with three: c climbs over the backs of both, and stands on the shoulders of b |
| `throw_to(a, b, c, t)` | a throws b to c, who catches them from behind, 1.7 m away. `flip_to` is the same with a somersault on the way |
| `pyramid(&[&[a, b, c], &[d, e], &[f]], t, place, toward, seconds)` | on hands and knees, row on row, each with one less; the last one cheers |
| `on_rings(who, t, &rings, &[RingMove::LSit(1.0)])` | pulls up over `Rings`, holds `Support(s)`, `LSit(s)` or `Cross(s)`, and comes down. `Handstand(s)` is above the rings, `Swings(n)` and `Giants(n)` (all around) are in the hang |
| `balance(who, t, &beam, &[BeamMove::Cartwheel])` | gets on a `Beam`, walks to its end and jumps down. Also `Somersault`, `Backflip`, and `Turn`: back from here |
| `set_down(who, t, "backpack", place)`, `take_up(who, t)` | takes a bag off the back and puts it on the ground about 40 cm beside the feet, and puts it on again |
| `swim(who, t, &[place, ..], Stroke::Crawl)`, `swim_at(.., speed)` | also `Breast`. The places are on the water |
| `float(who, place, toward)` | begins the play in deep water |
| `take_off(who, t, "bag")`, `put_on(..)` | a mesh or a material of the character. `play.wears(who)` has the names |
| `look(who, t, Look::Role(other))` | also `At(place)`, `Node(ball)`, `Ahead`, `Camera` |
| `gesture(who, t, Gesture::Nod)` | `Shake`, `Tilt`, `Bow`, `Wave`, `Point(place)`, `Think` |
| `take(who, t, hand, node)`, `put(who, t, hand, place)` | within an arm's length. `place` is where it stands |
| `give(who, t, hand, other, hand)` | to someone 0.8 m away. `take` from someone does the same |
| `sip(who, t, hand)`, `bring(who, t, hand, Place::Mouth)` | with the thing in the hand |
| `hug(a, b, t, 2.0)`, `shake_hands(a, b, t)` | a goes to b |
| `hold_hands(a, b, t, until)` | also while both walk side by side, 0.5 m apart |
| `dance(who, t, 8.0, Dance::Groove, 118.0)` | `Cheer`, `Idol` (120), `Bon` (100), with the beats per minute of the music |
| `choreography(who, t, 120.0, &counts)` | your own dance, see below |
| `waltz(a, b, t, 12.0, 90.0)` | a leads |
| `guard(who, t, other)`, `strike(a, b, t, Blow::Punch, Reply::Dodge)` | a stage fight: `Kick`, `Hit`, `Block`, and `Fall` for the last one. Nobody is touched |
| `knock_down(who, t)`, `at_ease(who, t)` | on the back without a hit, and arms down after a fight |
| `music(t, &music, 1.0)`, `noises(1.0)` | see below |
| `feel(who, t, "happy", 0.4)` | the mood from then on: `sad`, `angry`, `surprised`, `relaxed` |
| `fall(Body::new(ball).from(12.0).speed(2.0, 0.0, 0.0))` | a thing falls, rolls or flies from then on |
| `perform(who, t, &motion)` | a `.vrma` motion on top |
| `say(who, t, &line)`, `say_to(who, None, ..)`, `narrate(t, &line)` | all others look at the speaker and nod |

`Line::from_wav(text, bytes)?` hears the vowels. `.sounds([("ko", 0.0, 0.1), ..])` with known times is
more exact.

### Dances

A dance is a list of counts. All that a count has is reached on its last beat, and what it does not have
stays (arms, feet) or goes back to the middle (knees, back, head).

```rust
let phrase = [
    Count::new(1.0).step(Foot::Right, -0.3, 0.0).arms(Arm::Side).down(0.06),
    Count::new(1.0).step(Foot::Left, -0.3, 0.0).arms(Arm::Clap),
    Count::new(1.0).step(Foot::Left, 0.0, 0.0).right(Arm::Up).left(Arm::Hip).sway(8.0),
    Count::new(1.0).step(Foot::Right, 0.0, 0.0).arms(Arm::Down),
];
let end = play.choreography(aoi, t, 120.0, &phrase.repeat(4));
play.choreography(ren, t, 120.0, &phrase.map(|c| c.mirrored()).repeat(4));
```

`step(foot, left, front)` is where that foot is when the dancer stands there, in meters from the first mark:
move both feet to move the dancer. Do not let one foot go through the other: the foot on the side of the
move goes first. Arms: `Down`, `Low`, `Side`, `High`, `Up`, `Front`, `Hip`, `Chest`, `Head`, `Clap`, `Cross`,
`Guard`, and `To(vec3(out, up, front))` in lengths of the arm. There are also `turn(degrees)` with steps of
both feet, `kick(foot, meters)`, `lean`, `twist` and `tilt`. Write 8 or 16 counts, repeat them, and change the
last two.

`turn(degrees)` is the direction from the start of the dance, not from the count before: a whole turn is 90,
180, 270, 360, with not more than 90 in a count. Dancers go on looking at whom they looked at before. For a
dance to the audience write `play.look(who, t, Look::Ahead)`.

### Ladders and water

```rust
// From the ground to the edge above. The last value is where people look who are on it.
let ladder = Ladder::new(vec3(2.0, 0.0, -1.0), vec3(2.0, 2.8, -1.1), Vec3::NEG_Z);
ladder.add_to(&mut set, &Material::standard(0x8a5a34)); // rungs where hands and feet go
let t = play.climb(aoi, t, &ladder);
```

Leave the edge above free for 0.6 m, and 0.8 m of floor behind it. A rung takes about 0.26 s, and the way
on and off 1.8 s.

Water is a plane or a `Waves` with a material that lets light through (`.opacity(0.7)`), and a floor below it.
`swim` begins where someone stands in the water up to the breast, or in deep water after `float`. At the end it
stands where it can. In deep water it stays with its head over the water, and can only `swim` on or `climb` a
ladder whose foot is 1 m below the water. `dive` and `jump_in` begin at the edge of a pier: the place is on the
water, 1.5 to 3 m before it for a dive and 0.8 to 2 m for a jump. A dive needs 1.5 m of water. Then `swim` on.
The hands are busy in all of these: nothing can be taken or waved.

### Trees and rocks

`scramble` finds holds on whatever the set has between someone and `top`: a trunk, a rock, a wall, a fence. The
surface has to be about upright. A roof or a ledge may stick out up to half a meter: hands take its edge and the
body goes around it. `top` is where they stand afterwards, 0.3 to 0.6 m behind the edge. When a trunk goes on
above a branch, put `top` on the branch: they walk around and go up beside the trunk. Where the room above is too
low to stand (a loft, a cave) they end on their knees, and `crawl` goes on from there. It takes 1.4 s for 33 cm:
cut on the way.
Show it from the side.

### Tricks

`trick` begins where someone stands. It needs free floor: 1.7 m to the front for `Roll`, 3.4 m to the side for
`Cartwheel`, 1.3 m to the front for `Handstand`, 0.7 m to the front for `Somersault`, 0.5 m to the back for
`Backflip` and `Twist`, and 2.5 m of height. `Spin` is a jump with a whole turn, and `Twist` a stretched backflip
with one. `DoubleTwist` and `DoubleBackflip` need 3.2 m of height. A cartwheel looks best from the front and all others from the side. `take_off` a bag before. For more
tricks in a row call it again: each one returns when both feet stand.

```rust
// 1.3 times as high as she is for pull-ups and swings, 1.4 times for giants, and 0.6 times for a hip
// circle (逆上がり)
let bar = Bar::new(vec3(2.0, 0.0, 0.0), Vec3::X, 2.05, 1.6);
bar.add_to(&mut set, 0.0, &Material::standard(0x5577aa));
let t = play.exercise(aoi, t, &bar, Exercise::Swings(3));
```

People who walk or run go around others: who stands there, and who goes across at that time. They wait up to two
seconds for a free way. It does not matter who comes first in the script: a way that is there already is bent later,
in the same time. Where there is no room, they go through, and `review` says it.

They walk to the bar by themselves. `leapfrog` needs a run-up of 2 m and 1.3 m behind the one who bends. Before a
`piggyback` the rider walks around to the back, and the carrier puts a bag from the back on the ground. Call
`take_up` later to get it again. For a `lift` they walk to each other and look at each other. Let the taller one
lift, with 1 m of free room around. `Toss` and `throw_to` go as high as the room allows: below a ceiling of 2.4 m the
throw is low, and 3 m look best. Both can talk, but their hands are not free. Double turns, `Flip` and `flip_to` need
about 3 m of height, `on_shoulders` twice and `tower` three times the height of people; `review` says when a head or a
leg goes into a ceiling.

`Rings::new` and `Beam::new` say where they are, and `add_to` puts them into the set before `Play::new`, as for a
`Bar`. Hang the rings 1.25 to 1.5 times as high as the one who uses them, and for a handstand or giants their beam 2.5 m
over the rings. A beam is at most half a meter high, and a
cartwheel needs 3.6 m of it. A `pyramid` needs half a meter for each one of the lowest row and 2 m of free room
behind it. Put the light ones on top.

### Fights

`guard` for both, then one `strike` after the other: each returns when both are ready again. The one who
strikes walks up by itself and that takes time, so put the marks 1 to 1.5 m apart. A strike takes 1 to 2 s.
End with `Reply::Fall`, `at_ease` for who stands, and `stand` for who lies. Show it from the side.

### Music and small sounds

`Music::new(Tune::Festival, 100.0, 20.0)` makes 20 s of music with 100 beats in a minute, with an intro, a
theme that comes back, a middle part and an ending. It needs no license. The others: `Pop` (118) for dances,
`Waltz` (90), `Calm` (70) under talk, `Sad` (62), `Tense` (100) for danger, `Brave` (132) for a fight or a
journey. `Music::variation(tune, bpm, seconds, 3)` has another melody for each number: listen to some and take
one. Give it the length of the scene, so that the ending comes at the cut. `Music::from_wav(&bytes)?` takes yours. `play.music(t, &music, 1.0)`
puts it under the voices, and softer while someone speaks. Begin a dance and its music at the same time with
the same beats. Each call of `music` adds a piece: one for each part of the story. Where nobody speaks the
last number can be 2. `play.noises(1.0)` adds steps, things that are put down, claps and hits. All is in `film.wav()`.

Hands are `Hand::Left`, `Right`, and `Both` for boxes, trays and bowls. Knees bend for what lies low.

Actors find the ground themselves: floors, hills, slopes and stairs of the set, up to 27 cm for a step. Only
x and z of a place count then. Treads of 28 cm or more and risers of 15 to 18 cm look best. Show stairs from
the side. Two people need 2 m of width.

Shots: `cut(t, Shot::Wide)`, `Two(a, b)`, `Medium(a)`, `Close(a)`, `Over(a, b)` from behind a to the face of
b, and `Fixed(camera)`. They find a free line to the faces, stay on the side of the audience
(`Play::front`), and follow someone who moves. `direct()` cuts by who speaks and who walks or sits down.
It does not know what matters else: cut yourself for a wave, a cup or a ball, before you call it. Your cuts
hold for at least 3 s.

`Close` is the head, `Medium` from the waist up, and `Wide` everyone from head to foot, with the whole way
that they go. `Two` shows people who look at each other from the side. When you want both faces, or for a
dance, a fight and a laugh to the audience, put the camera yourself:
`Shot::Fixed(Camera::perspective(36.0).at(0.0, 1.2, 5.0).look_at(vec3(0.0, 0.9, 0.0)))`.

How long it takes: sit 1.2 s, kneel 1.9 s, stand up 1.1 to 1.8 s, bow 2.0 s, wave 2.2 s, nod 0.9 s, lie down 3.6 s and up again 2.8 to 3.5 s, take or
put 1.4 s, sip 2.5 s, a step 0.5 s. To sit down people walk to the seat and turn around first: a mark half a
meter in front of it saves 3 s.

## Outdoors

- The ground reaches further than the camera sees: 60 m, with a darker strip as a road and a low curb.
- The sky is a picture far behind, or a large cylinder with `Material::unlit` and a baked color, open at the
  top. Set `cast_shadow = false` on it (`scene[sky].mesh_mut()`), or it keeps the sun out. It has to go
  around so far that side shots do not see its end.
- Hedges and trees: displaced boxes and balls (`.tessellate(0.1).displace(..)`) in two or three greens with
  leaves as instances. Houses far away: simple shapes in one color, bluer the further they are.
- The light comes from where the sun is in the picture. In the evening it is orange, and the shade violet:
  `Drawing { shade: Rgb::linear(0.5, 0.42, 0.62), ..Drawing::default() }`.

## What makes it good

- Begin a move before the last line ends: `t - 0.5`. Only waiting for each other looks like a machine.
- Someone always does something small: a look away, a nod, a hand to the cup. The review says when
  nothing happens for 3 s.
- Moods of 0.3 to 0.5. More is a mask. But each model has its own faces: look at each one that you use, some
  need 0.9. While someone speaks, the mood is weaker, so that the mouth can move.
- Close shots for what someone feels, wide ones for where they go. Not longer than 5 s without a reason.
- Cups and books on the side of the hand that takes them, 25 to 45 cm before the body.
- A thing that falls or rolls in begins outside of the picture. Let someone look at it: `Look::Node(ball)`.
  `film.falling().hits()` has the times for the sounds.

## Limits

- Moves that are not in the table need `.vrma` motions.
- Someone who lies down with a bag leans on it. Long things with bones (a robot arm) bend and lie on the ground.
  Long stiff things without bones (wings, a sword) turn aside where they are fixed.
- Hands hold things from the side, upright. A hug does not press clothes.
- Close faces are those of the model: it needs expressions and vowels. Without them, no mouth moves.
