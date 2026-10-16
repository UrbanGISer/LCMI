# rLCMI 讲解动画（Manim）

黑底、方块矩阵风格的 7 幕矢量动画，介绍 rLCMI 如何在百万级数据上刻画空间变异效应。
另有一套带英文旁白的 LCMI 专题讲解，在 [`lcmi_explainer/`](lcmi_explainer/README.md)。

## 成片与播放页面

两个带配音的成片（都带封面、封底和烧录字幕）：

| 成片 | 组成 |
|---|---|
| `media/rLCMI_overview_1080p60.mp4` | `CoverOverview` + s1–s7 + `BackCover` |
| `media/LCMI_explainer_1080p60.mp4` | `CoverExplainer` + x1–x8 + `BackCover` |

每个成片旁边有同名 `.srt`（字幕）和 `.chapters.txt`（章节起点）。双击 `index.html` 在浏览器里播放：
上方切换视频，右侧是可点击的章节和同步高亮的旁白稿。`media/` 不进 git，需要先渲染。

## 配音（TTS）

- 旁白稿：总览在 `overview_script.py`，讲解在 `lcmi_explainer/script.py`，封面封底在 `credits.py` 的 `CREDITS`。
- `python tts.py` 用微软 Edge 神经语音（默认 `en-US-AndrewNeural`）把每句合成为 mp3，存到 `audio/overview/`、`audio/credits/`、
  `lcmi_explainer/audio/`，并把每句时长写进 `durations.json`。只重做文字改过的句子；`--voice` 可换声音，`--force` 全部重做。
  需要联网，旁白文字会发送给微软的 TTS 服务。
- 渲染时每句旁白：显示字幕、在同一时刻插入对应音频，下一句等这句读完才开始，所以画面节奏由真实语音时长决定。
  每个场景的实际时间写到 `subs/<Scene>.srt`。
- `LCMI_SUBS=0` 不烧录字幕；`LCMI_AUDIO=0` 不加音频（按 150 词/分钟估算节奏）。

## 一键出片

```powershell
.\render_all.ps1 -Quality h
```

它依次渲染 18 个场景，运行 `build_videos.py` 拼接成片（统一音轨、合并字幕和章节），最后运行 `make_page.py` 更新播放页面。

| 文件 | 场景类 | 内容 |
|---|---|---|
| `s1_background.py` | `S1Background` | 空间变异效应：全局 β → β(u,v)；三种效应（梯度 / 热点 / 南北），f 可非线性；n 增长到 10⁶ |
| `s2_gwr_mgwr.py` | `S2GWR` | GWR 邻域窗口 + 局部直线拟合 vs 真实饱和曲线；换位置斜率变化；MGWR 多带宽；O(n²) 成本 |
| `s3_ml_explain.py` | `S3MLExplain` | ML 黑盒 + (u,v) 特征；每个位置 2^(p+1) 个 Shapley 联盟；成本随 n 爆炸（示意）；转向信息论 |
| `s4_mi_cmi.py` | `S4MICMI` | 韦恩图 MI；线性 / U 形 / 独立三例的 Pearson r 与 MI 对比；加 Z → CMI；缩进一个格子 → LCMI 地图；两步总览 |
| `s5_ridge_residual.py` | `S5Ridge` | 邻域数据矩阵 [Y \| xⱼ \| Z]；偏出 Z；k < m+1 时 ZᵀZ 奇异（特征值为 0）；+λR 把特征值抬起来；批量张量求解 |
| `s6_ksg.py` | `S6KSG` | 残差散点；第 k 近邻的 max-norm 方框 ε；nₓ、n_y 条带计数；KSG 公式；Î 落入格子 → 整张 S 曲面；S₁₋₃ 与真实 β 对比 |
| `s7_reconstruction.py` | `S7Reconstruction` | LOWESS 得 G（形状）；(S/S̄) ⊙ G = H；全局 α → ŷ 与 y 对比、R²；可选：距离×CMI 加权 WLS 局部 β；总结 |

所有数字都是真算的：`common.py` 里的 `toy()` 在 24×24 网格上生成
`y = Σ βⱼ(u,v)·fⱼ(xⱼ) + ε`，然后按 `lcmi.py` 的流程（ridge 残差 → KSG → S ⊙ G → α）跑一个精简版，
只用 numpy。参考结果：S 与真实 β 的相关为 0.55 / 0.83 / 0.83，WLS 局部 β 的相关约 0.97，R² ≈ 0.77。

## 安装

建议单独建一个环境：

```bash
conda create -n manim -c conda-forge python=3.11 manim -y
```

```bash
conda activate manim
```

LaTeX 可装可不装。装了（MiKTeX 或 TeX Live，需要 `latex` 在 PATH 上）公式用 MathTex 渲染；没装会自动退回 Unicode 文本，照样能出片。
想强制用纯文本，设置环境变量 `LCMI_NO_LATEX=1`。

## 渲染

在 `animation/` 目录下运行。先低清预览（快）：

```bash
manim -pql s4_mi_cmi.py S4MICMI
```

正式输出 1080p60：

```bash
manim -qh s7_reconstruction.py S7Reconstruction
```

其他常用参数：`-s` 只导出最后一帧 png；`--format gif` 输出 gif；`-t` 透明背景（方便叠到 PPT 里）。
视频输出在 `animation/media/videos/`。

## 改动入口

- 配色、字体：`common.py` 顶部（`AMBER`、`CYAN`、`SEQ_STOPS`、`DIV_STOPS`、`SANS`）。
- 示例数据：`toy(N=24, bw=60, k=6)`。N 调大，格子更细，但渲染也更慢。
- 屏幕文字都是英文，改各场景里的 `T("...")`；旁白改 `overview_script.py`，然后重跑 `python tts.py`。中文需要把 `SANS` 换成中文字体，例如 `"Microsoft YaHei"`。
- 署名信息（姓名、单位、实验室、网址、邮箱）在 `credits.py` 顶部。
- 第 3 幕的成本柱状图是**示意**（相对于 n 线性增长），不是实测时间；如果要换成论文里的实测数字，改 `heights` 和标签。
