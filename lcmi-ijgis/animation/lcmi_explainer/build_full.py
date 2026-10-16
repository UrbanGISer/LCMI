"""
build_full.py — concatenate the rendered explainer scenes into one video and merge their .srt files.

    python build_full.py            # 1080p60 (after `manim -qh` renders)
    python build_full.py 480p15     # low-quality previews

Writes media/LCMI_explainer_<quality>.mp4 and .srt next to it. Needs ffmpeg/ffprobe on PATH
(the conda-forge manim environment ships them).
"""

import os
import re
import subprocess
import sys

from script import SCENES

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "X1Setup": "x1_setup", "X2Theory": "x2_theory", "X3Ridge": "x3_ridge", "X4KSG": "x4_ksg",
    "X5Search": "x5_search", "X6Stage1": "x6_stage1", "X7Stage2": "x7_stage2", "X8Benchmark": "x8_benchmark",
}


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def parse_t(s):
    h, m, rest = s.split(":")
    sec, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000


def fmt_t(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main(quality="1080p60"):
    videos = [os.path.join(HERE, "media", "videos", FILES[s], quality, f"{s}.mp4") for s, _ in SCENES]
    missing = [v for v in videos if not os.path.exists(v)]
    if missing:
        sys.exit("missing renders:\n  " + "\n  ".join(missing))
    out_dir = os.path.join(HERE, "media")
    lst = os.path.join(out_dir, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for v in videos:
            f.write(f"file '{v.replace(os.sep, '/')}'\n")
    out_mp4 = os.path.join(out_dir, f"LCMI_explainer_{quality}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out_mp4], check=True)

    entries, offset = [], 0.0
    for (scene, _), v in zip(SCENES, videos):
        srt = os.path.join(HERE, "subs", f"{scene}.srt")
        if os.path.exists(srt):
            for a, b, text in re.findall(r"\d+\n(\S+) --> (\S+)\n(.*?)\n\n", open(srt, encoding="utf-8").read(), re.S):
                entries.append((offset + parse_t(a), offset + parse_t(b), text))
        offset += duration(v)
    out_srt = out_mp4[:-4] + ".srt"
    with open(out_srt, "w", encoding="utf-8") as f:
        for i, (a, b, text) in enumerate(entries, 1):
            f.write(f"{i}\n{fmt_t(a)} --> {fmt_t(b)}\n{text}\n\n")
    print(f"{out_mp4}  ({offset / 60:.1f} min)\n{out_srt}  ({len(entries)} cues)")


if __name__ == "__main__":
    main(*sys.argv[1:])
