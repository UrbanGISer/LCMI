# rLCMI 讲解动画（Manim）

黑底、方块矩阵风格的 7 幕矢量动画，介绍 rLCMI 如何在百万级数据上刻画空间变异效应。
另有一套带英文旁白的 LCMI 专题讲解，在 [`lcmi_explainer/`](lcmi_explainer/README.md)。

## 播放页面

双击 `index.html` 即可在浏览器里播放两个视频：上方切换视频，右侧是可点击的章节；讲解视频还有同步高亮的英文旁白稿。
视频文件在 `media/` 下，不进 git，需要先渲染（见下文和 `lcmi_explainer/README.md`）。
重新渲染后运行 `python make_page.py`（需要 ffprobe，manim 环境自带），更新章节时间和旁白。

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

一次渲染全部 7 幕（PowerShell）：

```powershell
.\render_all.ps1 -Quality h
```

其他常用参数：`-s` 只导出最后一帧 png；`--format gif` 输出 gif；`-t` 透明背景（方便叠到 PPT 里）。
视频输出在 `animation/media/videos/`。

## 改动入口

- 配色、字体：`common.py` 顶部（`AMBER`、`CYAN`、`SEQ_STOPS`、`DIV_STOPS`、`SANS`）。
- 示例数据：`toy(N=24, bw=60, k=6)`。N 调大，格子更细，但渲染也更慢。
- 屏幕文字都是英文，直接改各场景里的 `T("...")` 和 `self.say("...")` 就行。中文需要把 `SANS` 换成中文字体，例如 `"Microsoft YaHei"`。
- 第 3 幕的成本柱状图是**示意**（相对于 n 线性增长），不是实测时间；如果要换成论文里的实测数字，改 `heights` 和标签。
