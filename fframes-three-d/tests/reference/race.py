"""The time and the grain of Cycles for the `speed` benchmark of tests/cycles.rs.

    blender -b --factory-startup --python-exit-code 1 -P tests/reference/race.py -- DIR [SCENE ...]

DIR is the directory of the `export` test, see cycles.py.
"""

import json
import os
import runpy
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
folder, *names = sys.argv[sys.argv.index("--") + 1 :]
# The functions of cycles.py, without its scenes.
sys.argv[sys.argv.index("--") + 1 :] = [here]
cycles = runpy.run_path(os.path.join(here, "cycles.py"))
render, load = cycles["render"], cycles["load"]
render.__globals__["folder"] = folder

LARGE, SMALL = (1920, 1080), (960, 540)


def run(name, size, samples, seed, denoise=False):
    with open(os.path.join(folder, name + ".json")) as f:
        spec = json.load(f)
    spec.update(width=size[0], height=size[1], samples=samples, denoise=denoise)
    render.__globals__["seed"] = seed
    scene = load(spec)
    if size == LARGE:
        # The second frame of a film: Cycles keeps everything that did not change.
        scene.render.use_persistent_data = True
        render(scene, spec)
    return render(scene, spec)


for name in names or ("room", "studio", "sunlight", "bulbs"):
    run(name, LARGE, 1, 0, True)
    exact, _ = run(name, SMALL, 4096, 2)
    for denoise, what in ((False, "grain"), (True, "denoised")):
        _, seconds = run(name, LARGE, 64, 1, denoise)
        image, _ = run(name, SMALL, 64, 1, denoise)
        light = exact.mean(axis=2)
        error = ((image - exact) ** 2).mean(axis=2) / (light**2 + 0.01)
        value = np.sqrt(np.minimum(error, 10).mean())
        print(f"RACE {name}: {seconds:.2f} s, {what} {value:.4f}", flush=True)
    other, _ = run(name, SMALL, 64, 9, True)
    light = other.mean(axis=2)
    error = ((image - other) ** 2).mean(axis=2) / (light**2 + 0.01)
    value = np.sqrt(np.minimum(error, 10).mean() / 2)
    print(f"RACE {name}: flicker {value:.4f}", flush=True)
