#!/usr/bin/env python3
"""
Builds the material sounds of the shooting range (assets/audio/, mixer slots 17..30) from CC0 recordings by rubberduck:

    https://opengameart.org/content/75-cc0-breaking-falling-hit-sfx    sfx_breaking_and_falling.zip
    https://opengameart.org/content/25-cc0-bang-firework-sfx           25-CC0-bang-sfx.zip
    https://opengameart.org/content/100-cc0-sfx                        100-CC0-SFX_0.zip
    https://opengameart.org/content/100-cc0-metal-and-wood-sfx         100-CC0-wood-metal-SFX.zip

    python3 scripts/build_audio_bank.py <folder with the four zips>    (needs numpy and ffmpeg)

The explosion layers two cannon shots with a synthetic sub-bass sweep and a debris tail; the whoosh and the burning jet
are filtered noise. Output: 48 kHz 16-bit mono, peak -1 dBFS, trimmed and faded.
"""
import os, subprocess, sys, wave, zipfile
import numpy as np

SR = 48000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BFH, BANG, SFX, WM = "sfx_breaking_and_falling", "25-CC0-bang-sfx", "100-CC0-SFX_0", "100-CC0-wood-metal-SFX"
rng = np.random.default_rng(7)


def clip(pack, name, speed=1.0):
    with zipfile.ZipFile(os.path.join(sys.argv[1], pack + ".zip")) as z:
        data = z.read(next(n for n in z.namelist() if n.endswith("/" + name + ".ogg") or n == name + ".ogg"))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                         input=data, stdout=subprocess.PIPE, check=True).stdout
    a = np.frombuffer(raw, np.float32).astype(np.float64)
    a = a[np.argmax(np.abs(a) > 0.02 * np.abs(a).max()):]                       # no lead-in: the cue must land on the frame of the hit
    if speed != 1.0: a = np.interp(np.arange(0, len(a) - 1, speed), np.arange(len(a)), a)
    return a / np.abs(a).max()


def mix(n, *layers):
    out = np.zeros(int(n * SR))
    for a, gain, at in layers:
        i = int(at * SR); m = min(len(a), len(out) - i); out[i:i + m] += a[:m] * gain
    return out


def band(n, lo, hi):
    """Noise between two frequencies (Hz), n seconds."""
    k = int(n * SR); f = np.fft.rfftfreq(k, 1 / SR); s = np.fft.rfft(rng.standard_normal(k))
    s *= 1 / (1 + (lo / np.maximum(f, 1)) ** 4) / (1 + (f / hi) ** 4); a = np.fft.irfft(s, k); return a / np.abs(a).max()


def save(name, a, fade=.03):
    a = a / np.abs(a).max() * 0.88; k = int(fade * SR); a[-k:] *= np.linspace(1, 0, k)
    with wave.open(os.path.join(ROOT, "assets/audio", name + ".wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((a * 32767).astype("<i2").tobytes())
    e = np.cumsum(a ** 2); f = np.fft.rfftfreq(len(a), 1 / SR); s = np.abs(np.fft.rfft(a)) ** 2
    print(f"{name:14s} {len(a)/SR:5.2f} s   rms {20*np.log10(np.sqrt((a**2).mean())):6.1f} dB   90 % of the energy by {np.searchsorted(e, .9*e[-1])/SR:4.2f} s   centroid {(f*s).sum()/s.sum():6.0f} Hz")


if __name__ == "__main__":
    save("glass_break", mix(1.0, (clip(BFH, "bfh1_glass_breaking_01"), 1.0, 0), (clip(SFX, "glass_05"), 0.45, .03)))
    save("glass_break2", mix(1.0, (clip(BFH, "bfh1_glass_breaking_06"), 1.0, 0), (clip(BFH, "bfh1_glass_breaking_04"), 0.5, .02)))
    save("glass_tinkle", clip(BFH, "bfh1_glass_falling_01"))
    save("pot_break", mix(1.0, (clip(BFH, "bfh1_rock_breaking_02"), 0.8, 0), (clip(SFX, "dishes_01"), 0.8, 0)))
    save("wood_hit", mix(.42, (clip(WM, "wood_hit_03", .9), 1.0, 0), (clip(BFH, "bfh1_wood_breaking_02"), 0.5, .004)))
    save("wood_break", mix(1.0, (clip(BFH, "bfh1_wood_breaking_03", .85), 1.0, 0), (clip(WM, "wood_breaking_01"), 0.8, .02), (clip(WM, "wood_falling_05"), 0.45, .22)))
    save("metal_hit", mix(.6, (clip(BFH, "bfh1_metal_hit_02"), 1.0, 0), (clip(WM, "metal_hit_03"), 0.5, 0)))
    save("metal_clank", mix(.9, (clip(WM, "metal_slam_01", .8), 1.0, 0), (clip(SFX, "metal_04"), 0.5, 0)))
    save("gong", clip(SFX, "gong_01", .7), .3)
    save("dry_fire", clip(SFX, "switch_01"))
    save("chain", mix(.6, (clip(WM, "keys_02"), 1.0, 0), (clip(WM, "metal_hit_05"), 0.6, 0)))
    n = 3.2; t = np.arange(int(n * SR)) / SR
    sub = np.sin(2 * np.pi * np.cumsum(28 + 62 * np.exp(-t * 5)) / SR) * np.exp(-t * 2.6)
    crack = band(n, 250, 7000) * np.exp(-t * 11); tail = band(n, 120, 2200) * np.exp(-t * 2.3) * np.minimum(1, t * 18)
    save("explosion", np.tanh(1.7 * mix(n, (clip(BANG, "cannon_02", .62), 1.0, 0), (clip(BANG, "bang_06", .55), 0.7, 0), (sub, 0.7, 0), (crack, 1.3, 0),
                                        (tail, 1.2, 0), (clip(BFH, "bfh1_rock_falling_01"), 0.22, .55), (clip(BFH, "bfh1_rock_falling_03", .8), 0.16, 1.1))), .6)
    t = np.arange(int(.55 * SR)) / SR; save("whoosh", band(.55, 90, 700) * np.sin(np.pi * np.minimum(1, t / .55)) ** 2)
    t = np.arange(int(.62 * SR)) / SR; save("gas_jet", band(.62, 900, 5200) * (0.35 + 0.65 * t / .62))
