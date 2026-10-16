"""
make_page.py — build index.html, a local player page for the two final videos.

    python make_page.py

Reads what build_videos.py writes next to each video in media/: the .mp4, its .srt (narration cues)
and .chapters.txt (scene start times). Everything is embedded in the page, so index.html works when
opened directly from disk.
"""

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
QUALITY = "1080p60"

VIDEOS = [
    {
        "id": "overview",
        "title": "rLCMI overview",
        "subtitle": "From spatially varying effects to the two LCMI stages · 7 scenes, narrated",
        "stem": "media/rLCMI_overview",
    },
    {
        "id": "explainer",
        "title": "LCMI explainer",
        "subtitle": "Real Case-1 fit, search rules, both stages, accuracy and 10⁶ scaling · 8 scenes, narrated",
        "stem": "media/LCMI_explainer",
    },
]


def parse_srt(path: str):
    def t(s):
        h, m, rest = s.split(":")
        sec, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000

    if not os.path.exists(path):
        return []
    text = open(path, encoding="utf-8").read()
    return [{"start": round(t(a), 3), "end": round(t(b), 3), "text": body.strip()}
            for a, b, body in re.findall(r"\d+\n(\S+) --> (\S+)\n(.*?)\n\n", text, re.S)]


def collect():
    data = []
    for v in VIDEOS:
        base = os.path.join(HERE, f"{v['stem']}_{QUALITY}")
        chapters = [{"start": 0.0, "title": "Cover"}]
        with open(base + ".chapters.txt", encoding="utf-8") as f:
            for line in f:
                t, title = line.rstrip("\n").split("\t", 1)
                chapters.append({"start": float(t), "title": title})
        cues = parse_srt(base + ".srt")
        length = cues[-1]["end"] if cues else chapters[-1]["start"]
        data.append({"id": v["id"], "title": v["title"], "subtitle": v["subtitle"],
                     "src": f"{v['stem']}_{QUALITY}.mp4", "chapters": chapters, "cues": cues, "length": round(length, 3)})
    return data


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LCMI Animations</title>
<style>
  :root {
    --bg: #000000; --panel: #0d0d0f; --line: #222226; --fg: #e8e8e8; --muted: #8a8a8a;
    --accent: #f5b83d; --accent-soft: rgba(245, 184, 61, 0.12); --cyan: #3cc8e0;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 15px/1.5 "Segoe UI", system-ui, -apple-system, sans-serif; }
  header { max-width: 1280px; margin: 0 auto; padding: 28px 24px 8px; }
  h1 { margin: 0; font-size: 26px; font-weight: 650; letter-spacing: .2px; }
  h1 span { color: var(--accent); }
  .lede { color: var(--muted); margin: 4px 0 0; }
  nav { max-width: 1280px; margin: 18px auto 0; padding: 0 24px; display: flex; gap: 8px; flex-wrap: wrap; }
  nav button { background: var(--panel); color: var(--fg); border: 1px solid var(--line); border-radius: 8px;
               padding: 10px 16px; font: inherit; cursor: pointer; text-align: left; }
  nav button small { display: block; color: var(--muted); font-size: 12px; }
  nav button[aria-selected="true"] { border-color: var(--accent); background: var(--accent-soft); }
  nav button:focus-visible, .list button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  main { max-width: 1280px; margin: 16px auto 40px; padding: 0 24px;
         display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 20px; align-items: start; }
  .stage { min-width: 0; }
  video { width: 100%; aspect-ratio: 16 / 9; background: #000; border: 1px solid var(--line); border-radius: 10px; display: block; }
  .meta { display: flex; justify-content: space-between; gap: 12px; margin-top: 10px; color: var(--muted); font-size: 13px; flex-wrap: wrap; }
  .meta strong { color: var(--fg); font-weight: 600; }
  .missing { display: none; margin-top: 12px; padding: 12px 14px; border: 1px solid #5a2a2a; border-radius: 8px; color: #ffb4b4; background: #1a0d0d; font-size: 13px; }
  aside { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; overflow: hidden;
          display: flex; flex-direction: column; max-height: calc(100vh - 150px); position: sticky; top: 16px; }
  aside h2 { margin: 0; padding: 12px 14px 8px; font-size: 12px; text-transform: uppercase; letter-spacing: 1.2px; color: var(--muted); font-weight: 600; }
  .list { overflow-y: auto; padding: 0 6px 8px; }
  .list button { display: grid; grid-template-columns: 46px 1fr; gap: 8px; width: 100%; text-align: left;
                 background: none; border: 0; border-left: 2px solid transparent; color: var(--fg);
                 padding: 7px 8px; font: inherit; font-size: 14px; cursor: pointer; border-radius: 0 6px 6px 0; }
  .list button:hover { background: #16161a; }
  .list button time { color: var(--muted); font-variant-numeric: tabular-nums; font-size: 12px; padding-top: 2px; }
  .list button.active { border-left-color: var(--accent); background: var(--accent-soft); }
  .list button.active time { color: var(--accent); }
  #cues button { font-size: 13px; color: #bdbdbd; }
  #cues button.active { color: var(--fg); }
  .divider { border-top: 1px solid var(--line); }
  #chapters { flex: none; }
  #cue-panel { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }
  #cue-panel #cues { flex: 1 1 auto; min-height: 0; }
  #cue-panel[hidden] { display: none; }
  footer { max-width: 1280px; margin: 0 auto 28px; padding: 0 24px; color: var(--muted); font-size: 12px; }
  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; }
    aside { position: static; max-height: none; }
    #cues { max-height: 50vh; }
  }
</style>
</head>
<body>
<header>
  <h1><span>LCMI</span> animations</h1>
  <p class="lede">Two Manim videos rendered from this repository. Click a chapter or a line of narration to jump there.</p>
</header>
<nav role="tablist" id="tabs"></nav>
<main>
  <section class="stage">
    <video id="player" controls preload="metadata" playsinline></video>
    <div class="meta"><span id="now"><strong></strong></span><span id="desc"></span></div>
    <div class="missing" id="missing">This video file was not found next to the page. Render it first (see README.md), then reload.</div>
  </section>
  <aside>
    <h2>Chapters</h2>
    <div class="list" id="chapters"></div>
    <div id="cue-panel">
      <div class="divider"></div>
      <h2>Narration</h2>
      <div class="list" id="cues"></div>
    </div>
  </aside>
</main>
<footer>Lingbo Liu · HKUST-GZ | Harvard CGA · PlaceXAI Lab · <a href="https://place-x.ai" style="color:var(--cyan)">PLACE-X.AI</a> · lingboliu@hkust-gz.edu.cn<br>Files: <code>media/rLCMI_overview_1080p60.mp4</code> · <code>media/LCMI_explainer_1080p60.mp4</code> — rebuild with <code>python build_videos.py</code>, then <code>python make_page.py</code>.</footer>
<script>
const DATA = __DATA__;
const player = document.getElementById("player");
const tabs = document.getElementById("tabs");
const chapterList = document.getElementById("chapters");
const cueList = document.getElementById("cues");
const cuePanel = document.getElementById("cue-panel");
const missing = document.getElementById("missing");
let current = null, chapterBtns = [], cueBtns = [], lastChapter = -1, lastCue = -1;

const fmt = s => { s = Math.max(0, Math.floor(s)); return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); };

function row(start, label, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.innerHTML = "<time>" + fmt(start) + "</time><span></span>";
  b.lastChild.textContent = label;
  b.addEventListener("click", onClick);
  return b;
}

function seek(t) { player.currentTime = t + 0.01; player.play().catch(() => {}); }

function select(id, autoplay) {
  const v = DATA.find(d => d.id === id) || DATA[0];
  current = v; lastChapter = lastCue = -1;
  [...tabs.children].forEach(b => b.setAttribute("aria-selected", String(b.dataset.id === v.id)));
  missing.style.display = "none";
  player.src = v.src;
  document.querySelector("#now strong").textContent = v.title;
  document.getElementById("desc").textContent = "1080p60 · narrated";
  chapterList.replaceChildren(...(chapterBtns = v.chapters.map((c, i) => row(c.start, (i + 1) + ". " + c.title, () => seek(c.start)))));
  cueList.replaceChildren(...(cueBtns = v.cues.map(c => row(c.start, c.text, () => seek(c.start)))));
  cuePanel.hidden = v.cues.length === 0;
  try { localStorage.setItem("lcmi-tab", v.id); } catch (e) {}
  if (autoplay) player.play().catch(() => {});
}

function lastIndexAtOrBefore(items, t) {
  let k = -1;
  for (let i = 0; i < items.length; i++) { if (items[i].start <= t + 0.05) k = i; else break; }
  return k;
}

player.addEventListener("timeupdate", () => {
  if (!current) return;
  const t = player.currentTime;
  const ci = lastIndexAtOrBefore(current.chapters, t);
  if (ci !== lastChapter) {
    chapterBtns.forEach((b, i) => b.classList.toggle("active", i === ci));
    lastChapter = ci;
  }
  if (current.cues.length) {
    const qi = lastIndexAtOrBefore(current.cues, t);
    if (qi !== lastCue) {
      cueBtns.forEach((b, i) => b.classList.toggle("active", i === qi));
      if (qi >= 0) {  // scroll only the narration box, never the page
        const b = cueBtns[qi], box = cueList;
        const top = b.offsetTop - box.offsetTop;
        if (top < box.scrollTop || top + b.offsetHeight > box.scrollTop + box.clientHeight)
          box.scrollTo({ top: Math.max(0, top - box.clientHeight / 3), behavior: "smooth" });
      }
      lastCue = qi;
    }
  }
});
player.addEventListener("error", () => { missing.style.display = "block"; });

DATA.forEach(v => {
  const b = document.createElement("button");
  b.type = "button"; b.setAttribute("role", "tab"); b.dataset.id = v.id;
  b.innerHTML = "<span></span><small></small>";
  b.firstChild.textContent = v.title;
  b.lastChild.textContent = v.subtitle;
  b.addEventListener("click", () => select(v.id, false));
  tabs.appendChild(b);
});
let saved = null;
try { saved = localStorage.getItem("lcmi-tab"); } catch (e) {}
select(location.hash.slice(1) || saved || DATA[0].id, false);
</script>
</body>
</html>
"""


def main():
    data = collect()
    out = os.path.join(HERE, "index.html")
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    with open(out, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", blob))
    for v in data:
        print(f"{v['id']}: {len(v['chapters'])} chapters, {len(v['cues'])} cues, {v['length'] / 60:.1f} min")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
