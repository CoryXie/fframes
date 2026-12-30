# path-tracing

Three photorealistic shots: evening sun in a dusty room, light on the ground of a pool, and a
chick with 120,000 hairs.

![A chick looks at a feather](preview.jpg)

Everything is made in code, without models or textures from files. Install the denoiser once, then
look at the film and render it:

```sh
scripts/install-oidn.sh       # Open Image Denoise, about 50 MB
just preview path-tracing     # pause on a frame, and it gets sharper step by step
just render path-tracing      # examples/path-tracing/out.mp4
```

| Command | What it is for | Time on an M3 Pro |
| --- | --- | --- |
| `cargo run --release -- strip` | one image with 12 moments | 15 s |
| `cargo run --release -- render --draft` | the whole film in motion, at half the size | 5 min |
| `cargo run --release -- render` | the film, 9 seconds at 1080p with 64 samples | 38 min |

`--samples 256` makes it cleaner and takes four times as long. A GPU with ray tracing hardware is
needed: Apple M3 or newer, NVIDIA RTX, AMD RX 6000 or newer. Without one it renders on the CPU, about
a hundred times slower.
