"""
build_videos.py — join cover + scenes + back cover into the two final videos, with narration audio and .srt.

    python build_videos.py            # 1080p60 renders
    python build_videos.py 480p15     # low-quality previews

Outputs (media/ is git-ignored):
    media/rLCMI_overview_<q>.mp4  + .srt
    media/LCMI_explainer_<q>.mp4  + .srt

Each part is checked for an audio stream (a silent one is added if missing), the parts are joined with
ffmpeg's concat demuxer, and the per-scene subs/*.srt files are shifted by each part's start time.
Needs ffmpeg / ffprobe on PATH (the conda-forge manim environment ships them).
"""

import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXPL = os.path.join(HERE, "lcmi_explainer")

# (media root, scene file stem, Scene class, subs folder, chapter title or None)
CREDIT = lambda cls: (HERE, "credits", cls, os.path.join(HERE, "subs"), None)  # noqa: E731
VIDEOS = {
    "rLCMI_overview": [
        CREDIT("CoverOverview"),
        (HERE, "s1_background", "S1Background", os.path.join(HERE, "subs"), "Spatially varying effects"),
        (HERE, "s2_gwr_mgwr", "S2GWR", os.path.join(HERE, "subs"), "GWR / MGWR"),
        (HERE, "s3_ml_explain", "S3MLExplain", os.path.join(HERE, "subs"), "GeoShapley / XGeoML"),
        (HERE, "s4_mi_cmi", "S4MICMI", os.path.join(HERE, "subs"), "MI → CMI → LCMI"),
        (HERE, "s5_ridge_residual", "S5Ridge", os.path.join(HERE, "subs"), "Step 1a · Ridge residuals"),
        (HERE, "s6_ksg", "S6KSG", os.path.join(HERE, "subs"), "Step 1b · KSG estimator"),
        (HERE, "s7_reconstruction", "S7Reconstruction", os.path.join(HERE, "subs"), "Step 2 · Reconstruction"),
        CREDIT("BackCover"),
    ],
    "LCMI_explainer": [
        CREDIT("CoverExplainer"),
        (EXPL, "x1_setup", "X1Setup", os.path.join(EXPL, "subs"), "The benchmark"),
        (EXPL, "x2_theory", "X2Theory", os.path.join(EXPL, "subs"), "MI → CMI → LCMI"),
        (EXPL, "x3_ridge", "X3Ridge", os.path.join(EXPL, "subs"), "Ridge partialling"),
        (EXPL, "x4_ksg", "X4KSG", os.path.join(EXPL, "subs"), "The KSG estimator"),
        (EXPL, "x5_search", "X5Search", os.path.join(EXPL, "subs"), "Choosing k and bw"),
        (EXPL, "x6_stage1", "X6Stage1", os.path.join(EXPL, "subs"), "Stage 1 · Local CMI surfaces"),
        (EXPL, "x7_stage2", "X7Stage2", os.path.join(EXPL, "subs"), "Stage 2 · Reconstruction"),
        (EXPL, "x8_benchmark", "X8Benchmark", os.path.join(EXPL, "subs"), "Accuracy and scale"),
        CREDIT("BackCover"),
    ],
}


def run(*args):
    return subprocess.run(list(args), capture_output=True, text=True, check=True).stdout


def duration(path):
    return float(run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path).strip())


def has_audio(path):
    return bool(run("ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path).strip())


def normalise(src, dst):
    """Same codecs/params for every part so concat can copy: keep video, (re)encode or synthesise AAC audio.

    The audio is padded with silence to the video's length; otherwise every part's audio would end early
    and the following parts would drift ahead of their pictures after concatenation.
    """
    if has_audio(src):
        vdur = float(run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
                         "-of", "csv=p=0", src).strip())
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-c:v", "copy",
               "-af", f"apad=whole_dur={vdur:.3f}", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", dst]
    else:
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", dst]
    subprocess.run(cmd, check=True)


def srt_entries(path):
    def t(s):
        h, m, rest = s.split(":")
        sec, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000

    if not os.path.exists(path):
        return []
    text = open(path, encoding="utf-8").read()
    return [(t(a), t(b), body.strip()) for a, b, body in re.findall(r"\d+\n(\S+) --> (\S+)\n(.*?)\n\n", text, re.S)]


def fmt(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build(name, parts, quality):
    tmp = os.path.join(HERE, "media", "_parts", name)
    os.makedirs(tmp, exist_ok=True)
    listing, cues, chapters, offset = [], [], [], 0.0
    for root, stem, cls, subs, title in parts:
        src = os.path.join(root, "media", "videos", stem, quality, f"{cls}.mp4")
        if not os.path.exists(src):
            sys.exit(f"missing render: {src}")
        dst = os.path.join(tmp, f"{len(listing):02d}_{cls}.mp4")
        normalise(src, dst)
        listing.append(dst)
        if title:
            chapters.append((offset, title))
        cues += [(offset + a, offset + b, txt) for a, b, txt in srt_entries(os.path.join(subs, f"{cls}.srt"))]
        offset += duration(dst)
    lst = os.path.join(tmp, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        f.writelines(f"file '{p.replace(os.sep, '/')}'\n" for p in listing)
    out = os.path.join(HERE, "media", f"{name}_{quality}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    "-movflags", "+faststart", out], check=True)
    with open(out[:-4] + ".srt", "w", encoding="utf-8") as f:
        for i, (a, b, txt) in enumerate(cues, 1):
            f.write(f"{i}\n{fmt(a)} --> {fmt(b)}\n{txt}\n\n")
    with open(out[:-4] + ".chapters.txt", "w", encoding="utf-8") as f:
        f.writelines(f"{a:.3f}\t{t}\n" for a, t in chapters)
    print(f"{os.path.relpath(out, HERE)}  {offset / 60:.1f} min, {len(cues)} cues, {len(chapters)} chapters")


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "1080p60"
    for name, parts in VIDEOS.items():
        build(name, parts, q)
