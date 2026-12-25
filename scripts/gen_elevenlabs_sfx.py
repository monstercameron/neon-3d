#!/usr/bin/env python3
"""
Generate Shoothouse 48 kHz 16-bit PCM WAV audio clips via ElevenLabs Sound Generation API.

Reads ELEVENLABS_API_KEY from environment or Desktop/shared/api keys.md (never printed).
Decodes each clip via ffmpeg to zero-latency 48 kHz 16-bit PCM WAV in assets/audio/.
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
SHARED_KEYS = Path(r"C:\Users\mreca\Desktop\shared\api keys.md")

# (filename, prompt, duration_seconds, prompt_influence, channels, is_loop)
CLIPS = [
    (
        "gunshot.wav",
        "Close-up single 9mm tactical pistol gunshot fired inside an indoor concrete shooting range, sharp supersonic crack and punchy tight low-end boom",
        0.9, 0.55, 1, False,
    ),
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


def load_api_keys():
    keys = []
    for env_name in ("ELEVENLABS_API_KEY", "DF_ELEVENLABS_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val and val not in keys:
            keys.append(val)
    if SHARED_KEYS.exists():
        txt = SHARED_KEYS.read_text(encoding="utf-8", errors="ignore")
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
    keys = load_api_keys()
    if not keys:
        print("ERROR: No ElevenLabs API key found in env or Desktop/shared/api keys.md", file=sys.stderr)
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
