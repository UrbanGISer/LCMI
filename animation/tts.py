"""
tts.py — voice all narration with Microsoft Edge neural TTS (edge-tts) and record clip durations.

    python tts.py                 # all three sets, skip clips whose text is unchanged
    python tts.py --force         # re-synthesise everything
    python tts.py --voice en-US-AvaNeural

Writes <set>/audio/<key>.mp3 plus durations.json (seconds per key, and the text hash used for caching):
    audio/overview/      ← overview_script.py   (s1–s7)
    audio/credits/       ← credits.py CREDITS   (covers, back cover)
    lcmi_explainer/audio ← lcmi_explainer/script.py

Needs network access; the narration text is sent to Microsoft's TTS service.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VOICE = "en-US-AndrewNeural"
RATE = "+0%"

# spoken forms for acronyms the voice would otherwise read as words
SPOKEN = [
    (r"\brLCMI\b", "R L C M I"), (r"\bLCMI\b", "L C M I"), (r"\bCMI\b", "C M I"), (r"\bMI\b", "M I"),
    (r"\bMGWR\b", "M G W R"), (r"\bGWR\b", "G W R"), (r"\bKSG\b", "K S G"), (r"\bOLS\b", "O L S"),
    (r"\bXGeoML\b", "X Geo M L"), (r"\bGeoShapley\b", "Geo Shapley"), (r"\bLOWESS\b", "low-ess"),
    (r"\bX1\b", "X one"), (r"\bX2\b", "X two"), (r"\bX3\b", "X three"), (r"\bX j\b", "X j"),
]


def spoken(entry) -> str:
    if isinstance(entry, tuple):
        return entry[1]
    text = entry
    for pat, rep in SPOKEN:
        text = re.sub(pat, rep, text)
    return text


def load_sets():
    sys.path.insert(0, HERE)
    from overview_script import NARRATION as OV

    sys.path.insert(0, os.path.join(HERE, "lcmi_explainer"))
    import importlib.util

    spec = importlib.util.spec_from_file_location("explainer_script", os.path.join(HERE, "lcmi_explainer", "script.py"))
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)

    # credits.py imports manim; read CREDITS without importing it
    src = open(os.path.join(HERE, "credits.py"), encoding="utf-8").read()
    ns = {}
    block = src[src.index("_BY = ("): src.index("def tile_band")]
    exec(block, ns)
    return {
        os.path.join(HERE, "audio", "overview"): OV,
        os.path.join(HERE, "audio", "credits"): ns["CREDITS"],
        os.path.join(HERE, "lcmi_explainer", "audio"): ex.NARRATION,
    }


def duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


async def synth(text: str, path: str, voice: str, rate: str):
    import edge_tts

    for attempt in range(4):
        try:
            await edge_tts.Communicate(text, voice, rate=rate).save(path)
            return
        except Exception as e:  # network hiccups: retry a few times
            if attempt == 3:
                raise
            print(f"    retry ({e.__class__.__name__})")
            await asyncio.sleep(2 * (attempt + 1))


async def main(force: bool, voice: str, rate: str):
    for folder, narration in load_sets().items():
        os.makedirs(folder, exist_ok=True)
        meta_path = os.path.join(folder, "durations.json")
        meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
        hashes = meta.pop("_hash", {})
        made = 0
        for key, entry in narration.items():
            text = spoken(entry)
            h = hashlib.sha1(f"{voice}|{rate}|{text}".encode()).hexdigest()[:12]
            path = os.path.join(folder, f"{key}.mp3")
            if not force and hashes.get(key) == h and os.path.exists(path) and key in meta:
                continue
            await synth(text, path, voice, rate)
            meta[key] = round(duration(path), 3)
            hashes[key] = h
            made += 1
            print(f"  {os.path.relpath(path, HERE)}  {meta[key]:.1f}s")
        for stale in set(meta) - set(narration):
            meta.pop(stale, None)
            hashes.pop(stale, None)
        meta["_hash"] = hashes
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1, ensure_ascii=False)
        total = sum(v for k, v in meta.items() if k != "_hash")
        print(f"{os.path.relpath(folder, HERE)}: {made} new, {len(narration)} lines, {total / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--voice", default=VOICE)
    ap.add_argument("--rate", default=RATE)
    a = ap.parse_args()
    asyncio.run(main(a.force, a.voice, a.rate))
