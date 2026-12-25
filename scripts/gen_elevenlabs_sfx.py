#!/usr/bin/env python3
"""
Generate Shoothouse 48 kHz 16-bit PCM WAV audio clips via ElevenLabs Sound Generation API.

Reads ELEVENLABS_API_KEY from environment or "api keys.md" on the desktop (never printed).
Decodes each clip via ffmpeg to zero-latency 48 kHz 16-bit PCM WAV in assets/audio/.

    python3 scripts/gen_elevenlabs_sfx.py [--force]              the shoothouse bank (existing files are kept)
    python3 scripts/gen_elevenlabs_sfx.py --takes DIR [n]        n takes (4) of every bullet impact as DIR/<clip>_<take>.mp3
    python3 scripts/gen_elevenlabs_sfx.py --impacts DIR          measure the takes, keep the best of each, write assets/audio/hit_*.wav, ricochet*.wav, gunshot.wav

An impact has to land on the frame of the hit, so a take is cut at its attack. All impacts are then brought to the same
perceived loudness (loudest 50 ms, K-weighted, peaks rounded off softly): the volumes in scripts/range_game.lua mean what they say.
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "audio"
KEY_FILES = [Path.home() / "Desktop" / "api keys.md", Path.home() / "Desktop" / "shared" / "api keys.md"]

# (filename, prompt, duration_seconds, prompt_influence, channels, is_loop)
CLIPS = [
    (
        "slide_clack.wav",
        "Crisp metallic semi-automatic handgun slide snapping shut, close-up sharp steel mechanical click",
        0.5, 0.60, 1, False,
    ),
    (
        "shell_ping.wav",
        "Single tiny hollow brass 9mm bullet casing single dry light impact tick on dusty concrete floor, very short crisp realistic brass tap",
        0.5, 0.65, 1, False,
    ),
    (
        "steel_ding.wav",
        "Bullet hitting a heavy AR500 steel shooting range target, bright sharp metallic ricochet clang and clear resonant ring",
        1.0, 0.65, 1, False,
    ),
    (
        "impact_thud.wav",
        "9mm bullet hitting a heavy wooden tactical crate and concrete wall, punchy impact thud with crisp wood debris",
        0.6, 0.55, 1, False,
    ),
    (
        "reload_mag_out.wav",
        "Tactical pistol magazine release button click and empty metal magazine sliding cleanly out of grip",
        0.6, 0.60, 1, False,
    ),
    (
        "reload_mag_in.wav",
        "Slamming a loaded metal pistol magazine firmly into a handgun grip with a solid crisp mechanical lock click",
        0.6, 0.60, 1, False,
    ),
    (
        "reload_rack.wav",
        "Pulling back and releasing a metal handgun slide to chamber a round, heavy crisp double steel mechanical rack clack",
        0.7, 0.60, 1, False,
    ),
    (
        "footstep.wav",
        "Single tactical combat boot footstep stepping on a dusty indoor concrete warehouse floor",
        0.5, 0.60, 1, False,
    ),
    (
        "land_thud.wav",
        "Heavy tactical soldier landing from a short jump onto concrete floor in combat boots with subtle gear thud",
        0.6, 0.60, 1, False,
    ),
    (
        "ambience.wav",
        "Subtle atmospheric indoor concrete tactical warehouse shooting range room tone ambience, very quiet distant ventilation hum and dark industrial space",
        10.0, 0.50, 2, True,
    ),
    (
        "bgm_tactical.wav",
        "Dark cinematic tactical espionage instrumental background music loop, deep pulsing analog synth bass, subtle moody atmospheric pads, minimal tight electronic percussion, modern military training range soundtrack, seamless loop, no vocals",
        16.0, 0.55, 2, True,
    ),
    (
        "ambient_metal.wav",
        "Distant eerie metallic warehouse steel beam creak and faint air duct echo inside a large concrete indoor shooting range",
        2.4, 0.55, 1, False,
    ),
    (
        "ambient_distant.wav",
        "Faint muffled distant heavy steel bunker door thump and industrial pipe rumble echoing across an empty concrete warehouse",
        2.2, 0.55, 1, False,
    ),
]


# Bullet impacts and the shot itself: (clip, prompt, seconds asked for, seconds kept, loudness offset in dB, wanted spectral centroid in Hz)
IMPACTS = [
    ("hit_concrete", "Single 9mm bullet striking a solid concrete wall, sharp dry stone crack with a burst of dust and a few small chips of concrete falling, very close, no gunshot", 1.2, .75, 0, 3200),
    ("hit_concrete2", "Rock struck once by a hammer and chipping, one sharp hard crack then tiny stone crumbs trickling down, dry close-up foley", 1.2, .75, 0, 3600),
    ("hit_wood", "Single bullet punching into a thick wooden plank, hard dry knock with a crack of splintering wood, close-up foley, no gunshot", 1.0, .55, 0, 1800),
    ("hit_sheet", "Single bullet punching through the thin sheet metal of an empty steel oil drum, short hollow metallic bang with a brief ring, close-up, no gunshot", 1.2, .80, 0, 2400),
    ("hit_can", "Single bullet hitting an empty aluminium soda can, light tinny metallic pop and crumple, close-up foley, no gunshot", 1.0, .35, -1, 3000),
    ("hit_card", "Single bullet punching through a taut cardboard target, short dry papery pop, close-up foley, no gunshot", 1.0, .30, -1, 2200),
    ("hit_plastic", "Single bullet hitting a hollow hard plastic traffic cone, short dull plastic crack and pop, close-up foley, no gunshot", 1.0, .40, -1, 2000),
    ("hit_cloth", "Canvas flag snapping once in the wind, one crisp short fabric snap and rustle, dry close-up foley", 1.0, .45, -2, 1800),
    ("ricochet", "Western movie bullet ricochet, one sharp ping and a fast descending whine, single, dry", 1.5, 1.10, -2, 3500),
    ("ricochet2", "Bullet glancing off concrete and buzzing past, short tumbling whirring ricochet whine, no gunshot", 1.5, 1.00, -2, 3000),
    ("hit_steel", "Single bullet splattering against a thick heavy steel plate, hard dull metallic clank with very short ring, close-up, no gunshot", 1.2, .60, 0, 2800),
    ("gunshot", "One single 9mm pistol shot in an indoor concrete range, loud powerful punchy blast with deep body and a short dense room tail, close microphone", 1.2, .95, 5, 1500),
]


def generate(prompt, seconds, influence=.6):
    err = None
    for key in load_api_keys():
        try:
            return call_elevenlabs(key, prompt, seconds, influence)
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:160].decode(errors='replace')}"
    raise SystemExit(f"ElevenLabs: {err or 'no API key found'}")


def impact_takes(folder, n):
    from concurrent.futures import ThreadPoolExecutor
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f"{c[0]}_{i}.mp3", c) for c in IMPACTS for i in range(n)]
    def one(job):
        if not job[0].exists(): job[0].write_bytes(generate(job[1][1], job[1][2])); print(job[0].name)
    with ThreadPoolExecutor(3) as pool: list(pool.map(one, jobs))


def k_weight(np, a):
    """Rough K-weighting (ITU-R BS.1770) in the frequency domain: +4 dB above 1.5 kHz, nothing below about 60 Hz."""
    f = np.fft.rfftfreq(len(a), 1 / 48000)
    return np.fft.irfft(np.fft.rfft(a) * (1 + .585 * f ** 2 / (f ** 2 + 1500 ** 2)) * f ** 2 / (f ** 2 + 55 ** 2), len(a))


def loudest(np, a, ms=50):
    n = 48 * ms
    e = np.cumsum(np.concatenate(([0], k_weight(np, a) ** 2))) if len(a) > n else np.array([0, (a ** 2).sum()])
    return 10 * np.log10((e[n:] - e[:-n]).max() / n + 1e-12) if len(a) > n else 10 * np.log10(e[1] / n + 1e-12)


def cut(np, mp3, keep):
    """-> samples from the attack on (0.6 ms of lead-in), measurements."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp3), "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"], stdout=subprocess.PIPE, check=True).stdout
    a = np.frombuffer(raw, np.float32).astype(np.float64); f = np.fft.rfftfreq(len(a), 1 / 48000)
    a = np.fft.irfft(np.fft.rfft(a) * f ** 2 / (f ** 2 + 45 ** 2), len(a)); a /= np.abs(a).max() + 1e-9
    env = np.sqrt(np.convolve(a ** 2, np.ones(48) / 48, "same")); at = int(np.argmax(env > .25 * env.max()))      # first loud millisecond
    top = int(np.argmax(env)); low = np.flatnonzero(env[max(0, top - 4800):top] < .2 * env[top])                  # the strongest event, back to where it starts
    if len(low): at = max(0, top - 4800) + int(low[-1])
    lead = env[:max(1, at - 240)].max(); a = a[max(0, at - 29):][:int(keep * 48000)]
    peak_at = int(np.argmax(np.abs(a))) / 48; s = np.abs(np.fft.rfft(a)) ** 2; f = np.fft.rfftfreq(len(a), 1 / 48000); c = (f * s).sum() / s.sum()
    e2 = np.sqrt(np.convolve(a ** 2, np.ones(480) / 480, "same")); late = e2[int(.06 * 48000):].max() / e2.max()    # a second bang after the hit is a wrong take
    return a, dict(lead=lead, peak_ms=peak_at, centroid=c, late=late, sec=len(a) / 48000)


def impact_clips(folder):
    import numpy as np
    TARGET = -13.0                                                              # dB, loudest 50 ms
    for name, _, _, keep, offset, want in IMPACTS:
        best = None
        for mp3 in sorted(folder.glob(name + "_[0-9]*.mp3")):
            a, m = cut(np, mp3, keep); tail = name.startswith("ricochet")
            cost = abs(np.log2(m["centroid"] / want)) + m["peak_ms"] / (120 if tail else 25) + (0 if tail else 3 * max(0, m["late"] - .25)) + 3 * m["lead"] + 3 * max(0, keep * .6 - m["sec"])
            print(f"  {mp3.name:22s} attack {m['peak_ms']:6.1f} ms  centroid {m['centroid']:6.0f} Hz  late {m['late']:.2f}  lead {m['lead']:.2f}  {m['sec']:.2f} s  cost {cost:.2f}")
            if best is None or cost < best[0]: best = (cost, a, mp3.name)
        a = best[1]; k = min(len(a) // 3, 4800); a[-k:] *= np.linspace(1, 0, k) ** 2; a[:24] *= np.linspace(0, 1, 24)
        if name == "gunshot":                                                   # a pressure thump under the blast, 95 Hz falling to 45, for speakers that can
            t = np.arange(len(a)) / 48000; a = a / np.abs(a).max() * np.exp(-8.0 * t) + .55 * np.sin(2 * np.pi * np.cumsum(45 + 50 * np.exp(-t * 22)) / 48000) * np.exp(-t * 13)
        g = 1.0                                                                 # soft ceiling at 0.89: louder clips keep their body and lose only the needle
        for _ in range(24): g *= 10 ** ((TARGET + offset - loudest(np, .89 * np.tanh(a * g / .89))) / 20 * .8); g = min(g, 12)
        out = .89 * np.tanh(a * g / .89)
        with wave.open(str(OUT_DIR / (name + ".wav")), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000); w.writeframes((out * 32767).astype("<i2").tobytes())
        print(f"{name:14s} <- {best[2]:20s} {len(out)/48000:.2f} s  peak {np.abs(out).max():.2f}  loudness {loudest(np, out):6.1f} dB")


def load_api_keys():
    keys = []
    for env_name in ("ELEVENLABS_API_KEY", "DF_ELEVENLABS_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val and val not in keys:
            keys.append(val)
    for key_file in KEY_FILES:
        if not key_file.exists():
            continue
        txt = key_file.read_text(encoding="utf-8", errors="ignore")
        for var_name in ("ELEVENLABS_API_KEY", "DF_ELEVENLABS_API_KEY"):
            m = re.search(rf"^{var_name}\s*=\s*(\S+)", txt, re.M)
            if m and m.group(1).strip() not in keys:
                keys.append(m.group(1).strip())
    return keys


def call_elevenlabs(api_key, prompt, duration_s, influence):
    url = "https://api.elevenlabs.io/v1/sound-generation?output_format=mp3_44100_128"
    payload = json.dumps({
        "text": prompt,
        "duration_seconds": duration_s,
        "prompt_influence": influence,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def convert_to_48k_wav(mp3_bytes, out_wav: Path, channels: int, is_loop: bool):
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tf.write(mp3_bytes)
        tmp_mp3 = Path(tf.name)
    tmp_raw = tmp_mp3.with_suffix(".wav")
    try:
        af_parts = []
        if not is_loop:
            # Trim leading silence for zero-latency shot/foley trigger alignment
            af_parts.append("silenceremove=start_periods=1:start_duration=0:start_threshold=-42dB")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(tmp_mp3),
            "-ac", str(channels),
            "-ar", "48000",
        ]
        if af_parts:
            cmd += ["-af", ",".join(af_parts)]
        cmd += ["-c:a", "pcm_s16le", str(tmp_raw)]
        subprocess.run(cmd, check=True)

        # Read PCM samples for exact peak normalization + clean fade/seamless loop crossfade
        with wave.open(str(tmp_raw), "rb") as w:
            nch = w.getnchannels()
            nframes = w.getnframes()
            raw = w.readframes(nframes)
        samples = list(struct.unpack(f"<{nframes * nch}h", raw))
        if not samples:
            raise RuntimeError(f"Empty decoded audio for {out_wav.name}")

        if is_loop and nframes > 48000:
            # Make a seamless loop by overlapping the last 1.0s (music) or 0.5s (ambience) onto the head
            is_bgm = "bgm" in out_wav.name.lower()
            xf = 48000 if (is_bgm and nframes > 96000) else 24000
            keep = nframes - xf
            out = [0.0] * (keep * nch)
            for i in range(keep):
                for c in range(nch):
                    out[i * nch + c] = float(samples[i * nch + c])
            for i in range(xf):
                t = i / float(xf)
                for c in range(nch):
                    head = float(samples[i * nch + c])
                    tail = float(samples[(keep + i) * nch + c])
                    out[i * nch + c] = head * t + tail * (1.0 - t)
            target_peak = (0.45 if is_bgm else 0.28) * 32767.0
        else:
            out = [float(s) for s in samples]
            fade = min(576, nframes // 4)
            for i in range(fade):
                g = float(fade - 1 - i) / float(fade)
                base = (nframes - fade + i) * nch
                for c in range(nch):
                    out[base + c] *= g
            is_amb_fx = out_wav.name.startswith("ambient_")
            target_peak = (0.42 if is_amb_fx else 0.88) * 32767.0

        peak = max(abs(x) for x in out) or 1.0
        scale = target_peak / peak
        clamped = [max(-32767, min(32767, int(round(x * scale)))) for x in out]

        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(nch)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(struct.pack(f"<{len(clamped)}h", *clamped))

        final_frames = len(clamped) // nch
        final_peak = max(abs(x) for x in clamped)
        rms = (sum(x * x for x in clamped) / len(clamped)) ** 0.5
        return final_frames, nch, final_peak, rms
    finally:
        tmp_mp3.unlink(missing_ok=True)
        tmp_raw.unlink(missing_ok=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--takes" in sys.argv:
        i = sys.argv.index("--takes"); return impact_takes(Path(sys.argv[i + 1]), int(sys.argv[i + 2]) if len(sys.argv) > i + 2 else 4)
    if "--impacts" in sys.argv:
        return impact_clips(Path(sys.argv[sys.argv.index("--impacts") + 1]))
    keys = load_api_keys()
    if not keys:
        print("ERROR: No ElevenLabs API key found in env or in \"api keys.md\" on the desktop", file=sys.stderr)
        sys.exit(1)

    force = "--force" in sys.argv
    active_key_idx = 0

    for fname, prompt, dur, infl, ch, is_loop in CLIPS:
        out_path = OUT_DIR / fname
        if out_path.exists() and not force:
            with wave.open(str(out_path), "rb") as w:
                print(f"[SKIP] {fname:18s} {w.getnchannels()}ch {w.getnframes()/48000:.2f}s ({out_path.stat().st_size:,} B)")
            continue

        mp3_bytes = None
        last_err = None
        for attempt in range(len(keys)):
            kidx = (active_key_idx + attempt) % len(keys)
            try:
                mp3_bytes = call_elevenlabs(keys[kidx], prompt, dur, infl)
                active_key_idx = kidx
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")[:240]
                last_err = f"HTTP {e.code}: {body}"
                print(f"[WARN] key#{kidx} failed for {fname}: {last_err}", file=sys.stderr)
            except Exception as e:
                last_err = str(e)
                print(f"[WARN] key#{kidx} error for {fname}: {last_err}", file=sys.stderr)

        if mp3_bytes is None:
            print(f"[FAIL] Could not generate {fname}: {last_err}", file=sys.stderr)
            sys.exit(1)

        nframes, nch, peak, rms = convert_to_48k_wav(mp3_bytes, out_path, ch, is_loop)
        print(f"[OK]   {fname:18s} {nch}ch  {nframes:7d} frm ({nframes/48000:4.2f}s)  "
              f"peak={peak:5d} rms={rms:6.1f}  ({out_path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
