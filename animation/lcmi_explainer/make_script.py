"""Regenerate script.md (narration + on-screen notes + timings) from script.py and any rendered .srt files."""

import os
import re

from script import NARRATION, SCENES, WPM, seconds

HERE = os.path.dirname(os.path.abspath(__file__))

# which beats belong to which scene (by key prefix order in each scene file)
SCENE_FILES = {
    "X1Setup": "x1_setup.py", "X2Theory": "x2_theory.py", "X3Ridge": "x3_ridge.py", "X4KSG": "x4_ksg.py",
    "X5Search": "x5_search.py", "X6Stage1": "x6_stage1.py", "X7Stage2": "x7_stage2.py", "X8Benchmark": "x8_benchmark.py",
}


def beats_in(fname):
    src = open(os.path.join(HERE, fname), encoding="utf-8").read()
    return re.findall(r'self\.beat\("([a-z0-9_]+)"', src)


def srt_starts(scene):
    path = os.path.join(HERE, "subs", f"{scene}.srt")
    if not os.path.exists(path):
        return None
    return re.findall(r"(\d\d:\d\d:\d\d),\d+ -->", open(path, encoding="utf-8").read())


def full_starts():
    """Narration text -> start time in the joined video (../media/LCMI_explainer_*.srt from build_videos.py)."""
    for q in ("1080p60", "720p30", "480p15"):
        path = os.path.join(HERE, "..", "media", f"LCMI_explainer_{q}.srt")
        if os.path.exists(path):
            text = open(path, encoding="utf-8").read()
            return {body.strip(): a for a, body in re.findall(r"\d+\n(\d\d:\d\d:\d\d),\d+ --> \S+\n(.*?)\n\n", text, re.S)}
    return None


def main():
    out = ["# LCMI explainer — narration script", "",
           f"Read at about {WPM} words per minute; each beat in the video is at least that long.",
           "Timestamps in [brackets] are positions in the joined video when it has been built (../build_videos.py), "
           "otherwise positions within each scene, or estimated durations.", ""]
    total = 0.0
    full = full_starts()
    for scene, title in SCENES:
        keys = beats_in(SCENE_FILES[scene])
        starts = srt_starts(scene)
        if full and all(NARRATION[k] in full for k in keys):
            starts = [full[NARRATION[k]] for k in keys]
        dur = sum(seconds(k) + 0.5 for k in keys)
        total += dur
        out += [f"## {title}  (`{scene}`, ≈ {dur:.0f} s of narration)", ""]
        for n, k in enumerate(keys):
            stamp = f"[{starts[n]}]" if starts and n < len(starts) else f"[≈ {seconds(k):.0f} s]"
            out += [f"**{stamp}** {NARRATION[k]}", ""]
    out += [f"---", f"Total narration ≈ {total / 60:.1f} min (excluding title cards and transitions).", ""]
    with open(os.path.join(HERE, "script.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"wrote script.md  ({total / 60:.1f} min narration)")


if __name__ == "__main__":
    main()
