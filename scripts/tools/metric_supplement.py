"""Build supplementary metric figures and tables from the archived evaluations.

Run directly, or via scripts/04_report.py. No inference or training is performed.
"""
from pathlib import Path
import csv
import hashlib
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "docs/paper"
FIGURES = ROOT / "docs/figures"
EVIDENCE = ROOT / "results/paper_cea/metrics_supplement"
MODELS = ["bcfxnet", "resunet", "cfxnet", "classical"]
NAMES = ["BCFX-Net", "ResUNet", "CFX-Net", "Classical"]
COLORS = ["#007A87", "#7966A8", "#D58939", "#727C87"]
KEYS = ["dice", "iou", "precision", "recall", "cldice", "centerline_f1_2px"]
LABELS = ["Dice", "Foreground IoU", "Precision", "Recall", "clDice", "Centerline F1"]
SHORT = ["Dice", "IoU", "Precision", "Recall", "clDice", "CL F1"]
CASES = ["random", "cross", "acute", "orthogonal", "parallel", "near_miss", "multi", "empty"]
SEEDS = [42, 43, 44]
TIE_ATOL = 1e-12


def load():
    arrays, hashes = {}, {}
    ids = cases = None
    for model in MODELS:
        runs = []
        tags = [model] if model == "classical" else [f"{model}_s{s}" for s in SEEDS]
        for tag in tags:
            path = ROOT / "results" / tag / "segmentation/per_image.json"
            rows = json.loads(path.read_text(encoding="utf-8"))
            current_ids = [r["id"] for r in rows]
            current_cases = [r["case"] for r in rows]
            if ids is None:
                ids, cases = current_ids, current_cases
            if len(rows) != 512 or len(set(current_ids)) != 512:
                raise ValueError(f"{tag}: expected 512 unique test images")
            if current_ids != ids or current_cases != cases:
                raise ValueError(f"{tag}: image IDs or categories do not align")
            values = np.array([[r[k] for k in KEYS] for r in rows])
            if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise ValueError(f"{tag}: invalid metric values")
            runs.append(values)
            hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        arrays[model] = np.stack(runs)
    reference_path = ROOT / "results/summary/historical_reference.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    hashes[reference_path.relative_to(ROOT).as_posix()] = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    params = {r["architecture"]: r["parameters"] for r in reference}
    for r in reference:
        if r["architecture"] not in arrays:
            continue
        seed_means = arrays[r["architecture"]].mean(axis=1)
        for j, key in [(0, "dice"), (4, "cldice"), (5, "centerline_f1")]:
            np.testing.assert_allclose(seed_means[:, j].mean(), r[key]["mean"], atol=1e-12, rtol=0)
            if len(seed_means) > 1:
                np.testing.assert_allclose(seed_means[:, j].std(ddof=1), r[key]["sd"], atol=1e-12, rtol=0)
    return arrays, np.array(cases), ids, params, hashes


def summarize(values):
    """Image macro means per run, followed by mean and sample SD across runs."""
    seed_means = values.mean(axis=1)
    return {
        "mean": seed_means.mean(axis=0).tolist(),
        "sd": seed_means.std(axis=0, ddof=1).tolist() if len(seed_means) > 1 else None,
        "per_seed": seed_means.tolist(),
    }


def analyze(arrays, cases, params):
    subsets = {"all": np.ones(len(cases), dtype=bool), "nonempty": cases != "empty", "empty": cases == "empty"}
    report = {
        "metrics": KEYS,
        "aggregation": "Mean over images within each seed; mean and sample SD over seed means.",
        "distribution": "One value per image after averaging its scores over training seeds; not a mask ensemble.",
        "paired_gain": "BCFX minus comparator on the same image, after averaging scores over each model's seeds.",
        "inference": "Descriptive statistics only; no confidence intervals or significance claims.",
        "tie_atol": TIE_ATOL,
        "models": {},
        "paired": [],
    }
    for model in MODELS:
        per_image = arrays[model].mean(axis=0)
        quantiles = np.quantile(per_image, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0, method="linear")
        report["models"][model] = {
            "parameters": params[model],
            "subsets": {k: {"n_images": int(mask.sum()), **summarize(arrays[model][:, mask])}
                        for k, mask in subsets.items()},
            "scenarios": {c: {"n_images": int((cases == c).sum()), **summarize(arrays[model][:, cases == c])}
                          for c in CASES},
            "quantiles": dict(zip(["p10", "q1", "median", "q3", "p90"], quantiles.tolist())),
            "below_080": (per_image < .8).sum(axis=0).tolist(),
        }
    for model in MODELS[1:]:
        delta = arrays["bcfxnet"].mean(axis=0) - arrays[model].mean(axis=0)
        for j, key in enumerate(KEYS):
            win = int((delta[:, j] > TIE_ATOL).sum())
            loss = int((delta[:, j] < -TIE_ATOL).sum())
            report["paired"].append({
                "comparator": model, "metric": key,
                "mean_gain_pp": float(delta[:, j].mean() * 100),
                "median_gain_pp": float(np.median(delta[:, j]) * 100),
                "wins": win, "ties": len(cases) - win - loss, "losses": loss,
                "win_percent": win / len(cases) * 100,
            })
    return report


def style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.titlesize": 9,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": .6,
        "savefig.facecolor": "white",
    })


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.16)
    ax.set_axisbelow(True)


def distributions(arrays, report):
    fig, axes = plt.subplots(2, 3, figsize=(7.48, 5.1), layout="constrained")
    for j, ax in enumerate(axes.flat):
        data = [arrays[m].mean(axis=0)[:, j] for m in MODELS]
        boxes = ax.boxplot(data, patch_artist=True, widths=.55, whis=(10, 90), showfliers=False,
                          medianprops={"color": "#202830", "linewidth": 1.2})
        for box, color in zip(boxes["boxes"], COLORS):
            box.set(facecolor=color, alpha=.65)
        for i, model in enumerate(MODELS):
            ax.text(i + 1, .05, f'{report["models"][model]["quantiles"]["median"][j]:.3f}',
                    ha="center", fontsize=7, color=COLORS[i])
        ax.set(title=f"({chr(97+j)}) {LABELS[j]}", ylim=(0, 1.03), ylabel="Score",
               xticks=range(1, 5), xticklabels=NAMES)
        ax.tick_params(axis="x", rotation=35)
        clean(ax)
    return fig


def paired_gains(arrays):
    fig, axes = plt.subplots(2, 3, figsize=(7.48, 5), layout="constrained")
    for j, ax in enumerate(axes.flat):
        for i, model in enumerate(MODELS[1:], 1):
            delta = 100 * (arrays["bcfxnet"].mean(axis=0)[:, j] - arrays[model].mean(axis=0)[:, j])
            x = np.sort(delta)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post",
                    color=COLORS[i], label=NAMES[i], linewidth=1.2)
        ax.axvline(0, color="#24313B", lw=.8, ls="--")
        ax.set(title=f"({chr(97+j)}) {LABELS[j]}", xlabel="BCFX gain (percentage points)",
               ylabel="Cumulative image fraction", xlim=(-100, 100), ylim=(0, 1.02),
               xticks=[-100, -50, 0, 50, 100])
        clean(ax)
    axes[0, 0].legend(frameon=False, fontsize=6.5, loc="upper left")
    return fig


def scenario_heatmaps(report):
    fig, axes = plt.subplots(3, 2, figsize=(7.48, 8.8), layout="constrained")
    counts = report["models"]["bcfxnet"]["scenarios"]
    for j, ax in enumerate(axes.flat):
        values = np.array([[report["models"][m]["scenarios"][c]["mean"][j] for m in MODELS] for c in CASES])
        im = ax.imshow(values, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set(title=f"({chr(97+j)}) {LABELS[j]}",
               xticks=range(4), xticklabels=NAMES, yticks=range(8),
               yticklabels=[f'{c.replace("_", " ")} ({counts[c]["n_images"]})' for c in CASES])
        ax.tick_params(axis="x", rotation=25, length=0)
        ax.tick_params(axis="y", length=0)
        for (r, col), value in np.ndenumerate(values):
            ax.text(col, r, f"{value:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if value > .65 else "#24313B")
    fig.colorbar(im, ax=axes, fraction=.02, pad=.02, label="Mean score", ticks=[0, .5, 1])
    return fig


def tradeoffs(report):
    fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.55), layout="constrained")
    offsets = [(-64, 18), (-64, -12), (-64, -38), (8, 10)]
    param_offsets = [(10, 5), (-45, -27), (-55, -27), (8, 8)]
    for i, model in enumerate(MODELS):
        row = report["models"][model]
        stats = row["subsets"]["all"]
        mean, sd = stats["mean"], stats["sd"]
        axes[0].errorbar(mean[3], mean[2], xerr=sd[3] if sd else None,
                        yerr=sd[2] if sd else None, fmt=["o", "s", "^", "D"][i],
                        color=COLORS[i], capsize=3, ms=6)
        axes[0].annotate(NAMES[i], (mean[3], mean[2]), xytext=offsets[i],
                         textcoords="offset points", fontsize=7, color=COLORS[i],
                         arrowprops={"arrowstyle": "-", "color": COLORS[i], "lw": .5})
        axes[1].errorbar(row["parameters"] / 1e6, mean[0], yerr=sd[0] if sd else None,
                        fmt=["o", "s", "^", "D"][i], color=COLORS[i], capsize=3, ms=6)
        axes[1].annotate(NAMES[i], (row["parameters"] / 1e6, mean[0]), xytext=param_offsets[i],
                         textcoords="offset points", fontsize=7, color=COLORS[i],
                         arrowprops={"arrowstyle": "-", "color": COLORS[i], "lw": .5})
    axes[0].set(title="(a) Foreground precision and recall", xlabel="Recall", ylabel="Precision",
                xlim=(.56, 1.005), ylim=(.65, 1))
    axes[1].set(title="(b) Model size and foreground overlap", xlabel="Learned parameters (millions)",
                ylabel="Dice", xlim=(-.5, 9.7), ylim=(.60, 1))
    for ax in axes:
        clean(ax)
    return fig


def seed_stability(report):
    fig, axes = plt.subplots(2, 3, figsize=(7.48, 5), layout="constrained")
    for j, ax in enumerate(axes.flat):
        all_values = []
        for i, model in enumerate(MODELS[:3]):
            values = np.array(report["models"][model]["subsets"]["all"]["per_seed"])[:, j]
            all_values.extend(values)
            ax.plot(SEEDS, values, marker=["o", "s", "^"][i], color=COLORS[i],
                    linewidth=1, markersize=4, label=NAMES[i])
        lo, hi = min(all_values), max(all_values)
        pad = max((hi - lo) * .3, .003)
        ax.set(title=f"({chr(97+j)}) {LABELS[j]}", xlabel="Training seed",
               ylabel="Test image-macro score", xticks=SEEDS, ylim=(lo-pad, hi+pad))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        clean(ax)
    axes[0, 0].legend(frameon=False, fontsize=6.5, loc="lower left")
    return fig


FIGURE_SPECS = [
    ("Figure_S2_metric_distributions", "逐图指标分布", distributions,
     "Figure S2. Distributions across 512 distinct test images. Each image contributes its score averaged over training seeds; this is not prediction ensembling. Boxes show Q1-Q3, black lines show medians, and whiskers show P10-P90. Outliers are hidden for readability but retained in all statistics. Bottom labels give medians. All score axes span 0-1."),
    ("Figure_S3_paired_gains", "逐图配对增益", paired_gains,
     "Figure S3. Empirical cumulative distributions of paired BCFX-Net minus comparator score differences. Scores are first averaged over seeds for each of the same 512 images. Positive differences favor BCFX-Net. Axes show percentage-point differences, not relative percent gains. Curves are descriptive and provide no significance test."),
    ("Figure_S4_scenario_metrics", "八类场景六指标热图", scenario_heatmaps,
     "Figure S4. Six metrics across all eight archived sampling categories. Cells show image-macro means averaged over seeds. Parentheses give distinct image counts. A common 0-1 color scale is used. Empty cases are retained; their scores follow the archived empty-mask convention. Category names describe the sampler."),
    ("Figure_S5_metric_tradeoffs", "精确率召回率与参数量取舍", tradeoffs,
     "Figure S5. (a) Foreground precision and recall at the archived evaluation settings; this is not a threshold-swept PR curve or AUC. (b) Dice versus learned parameter count. Error bars are sample SD across three seed-level means; Classical is evaluated once. Axes are cropped for readability. Parameter count is not inference latency or memory usage."),
    ("Figure_S6_seed_stability", "三个随机种子的稳定性", seed_stability,
     "Figure S6. Test image-macro scores for training seeds 42, 43 and 44. Each point averages all 512 test images. Lines connect model results only as visual guides. Learned methods are shown; the deterministic classical method has no training seeds. Each panel uses its own cropped score range. Variation across seeds is not a confidence interval."),
]


def fmt(stats, j):
    return f'{stats["mean"][j]:.4f}' + (f' +/- {stats["sd"][j]:.4f}' if stats["sd"] else "")


def make_tables(report):
    rows = report["models"]
    tables = []
    tables.append(("S1_overall", "Table S1. All six evaluation metrics",
                   ["Metric", *NAMES],
                   [[label, *[fmt(rows[m]["subsets"]["all"], j) for m in MODELS]]
                    for j, label in enumerate(LABELS)],
                   "512 images. Image-macro means, then mean +/- sample SD across three seeds. Classical has one deterministic evaluation."))
    tables.append(("S2_subsets", "Table S2. Empty-image sensitivity analysis",
                   ["Model", "Subset", "N", *SHORT],
                   [[NAMES[i], subset, rows[m]["subsets"][subset]["n_images"],
                     *[f'{v:.4f}' for v in rows[m]["subsets"][subset]["mean"]]]
                    for i, m in enumerate(MODELS) for subset in ["all", "nonempty", "empty"]],
                   "Means over seeds. N counts distinct images. Empty and nonempty subsets partition the full test set; no subset replaces the main result. SD values are retained in the JSON report."))
    tables.append(("S3_scenarios", "Table S3. Complete scenario-level metrics",
                   ["Model", "Category", "N", *SHORT],
                   [[NAMES[i], c.replace("_", " "), rows[m]["scenarios"][c]["n_images"],
                     *[f'{v:.4f}' for v in rows[m]["scenarios"][c]["mean"]]]
                    for i, m in enumerate(MODELS) for c in CASES],
                   "Mean across seed-level image-macro means. Category sample sizes are shared across methods. Full precision and seed SD values are retained in the JSON report."))
    tables.append(("S4_seeds", "Table S4. Individual seed results",
                   ["Model", "Seed", *SHORT],
                   [[NAMES[i], SEEDS[s] if m != "classical" else "single",
                     *[f"{v:.4f}" for v in values]]
                    for i, m in enumerate(MODELS)
                    for s, values in enumerate(rows[m]["subsets"]["all"]["per_seed"])],
                   "Each row is an image-macro mean over the same 512 test images. Three learned seeds are retained without selecting a best seed."))
    tables.append(("S5_distribution", "Table S5. Per-image distribution summaries",
                   ["Model", "Metric", "P10", "Q1", "Median", "Q3", "P90", "<0.80 (N)"],
                   [[NAMES[i], SHORT[j],
                     *[f'{rows[m]["quantiles"][q][j]:.4f}' for q in ["p10", "q1", "median", "q3", "p90"]],
                     rows[m]["below_080"][j]]
                    for i, m in enumerate(MODELS) for j in range(6)],
                   "512 seed-averaged image scores per method. Quantiles use linear interpolation. The 0.80 cutoff is a descriptive screen, not a validated failure criterion."))
    tables.append(("S6_paired", "Table S6. Paired BCFX-Net improvements",
                   ["Comparator", "Metric", "Mean pp", "Median pp", "Win", "Tie", "Loss", "Win %"],
                   [[NAMES[MODELS.index(r["comparator"])], SHORT[KEYS.index(r["metric"])],
                     f'{r["mean_gain_pp"]:+.3f}', f'{r["median_gain_pp"]:+.3f}',
                     r["wins"], r["ties"], r["losses"], f'{r["win_percent"]:.1f}']
                    for r in report["paired"]],
                   "Each comparison pairs the same 512 image IDs after averaging scores over seeds. pp = percentage points. Ties use absolute tolerance 1e-12. No independence across repeated predictions is assumed; no significance claim is made."))
    tables.append(("S7_parameters", "Table S7. Parameter counts and primary scores",
                   ["Model", "Parameters", "Params (M)", "Dice", "clDice", "CL F1"],
                   [[NAMES[i], f'{rows[m]["parameters"]:,}', f'{rows[m]["parameters"]/1e6:.3f}',
                     *[f'{rows[m]["subsets"]["all"]["mean"][j]:.4f}' for j in [0, 4, 5]]]
                    for i, m in enumerate(MODELS)],
                   "Parameter counts come from the restored historical reference. Classical has no learned parameters, which does not mean zero computational cost."))
    return tables


def escape_tex(value):
    return str(value).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("+/-", r"$\pm$")


def write_table_files(tables):
    for name, title, headers, rows, note in tables:
        with (EVIDENCE / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
        tex = [r"\begin{table}[!htbp]", r"\centering\footnotesize",
               r"\caption{" + escape_tex(title.split(". ", 1)[1] + ". " + note) + "}",
               r"\label{tab:metric_" + name.split("_", 1)[0] + "}",
               r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{" + "l" * len(headers) + "}",
               r"\toprule", " & ".join(map(escape_tex, headers)) + r" \\", r"\midrule"]
        tex += [" & ".join(map(escape_tex, row)) + r" \\" for row in rows]
        tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
        (PAPER / f"metrics_{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def table_page(pdf, title, headers, rows, note, page):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(.055, .94, title, fontsize=15, weight="bold", color="#203C49")
    fig.text(.055, .875, textwrap.fill(note, 145), fontsize=9, va="top", linespacing=1.5)
    ax = fig.add_axes([.055, .15, .89, .65])
    ax.axis("off")
    widths = np.array([max(len(str(h)), max(len(str(row[j])) for row in rows)) + 3
                       for j, h in enumerate(headers)], dtype=float)
    table = ax.table(cellText=rows, colLabels=headers, colWidths=widths / widths.sum(),
                     loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.65)
    for (r, _), cell in table.get_celld().items():
        cell.set_linewidth(.4)
        cell.set_edgecolor("#DEE5E9")
        if r == 0:
            cell.set_facecolor("#203C49")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F0F5F6" if r % 2 else "white")
    fig.text(.055, .06, "CottonCross | archived synthetic test evaluation | supplementary metrics", fontsize=8, color="#667680")
    fig.text(.94, .06, str(page), ha="right", fontsize=8, color="#667680")
    pdf.savefig(fig)
    plt.close(fig)


def write_docs(report, tables):
    docs = [
        "# 指标补充图表", "",
        "本页集中整理四种方法的 **6 项指标、5 组新增图、7 张补充表**。"
        "全部定量结果来自保留的 512 张合成测试图逐图记录，学习模型使用种子 42、43、44；未重新训练或推理。",
        "",
        "[查看图表 PDF 合集](metrics_supplement.pdf) · "
        "[统计与来源记录](../../results/paper_cea/metrics_supplement/report.json)", "",
        "## 统计口径", "",
        "- 总体和场景均值：先对每个种子的图像取均值，再对种子取均值；± 为种子均值的样本标准差。",
        "- 分布和配对比较：同一张图先对三个种子的**指标分数**取均值，再在 512 个不同图像间计算分位数或配对差；不是预测掩膜集成。",
        "- 配对增益 = BCFX-Net − 对比方法，以百分点（pp）表示；正数表示 BCFX-Net 更高。胜/平/负按图像计数，平局容差为 1e-12。",
        "- 空白图共 24 张，非空图共 488 张；不把 3×512 次预测当作 1536 个独立样本。不报告显著性或置信区间。",
        "- Dice 已等价于二值前景 F1；IoU 是前景 IoU；中心线 F1 容差为 2 像素。精确率—召回率图为固定工作点，不是 PR 曲线或 AP。",
        "", "## 可直接用于结果部分的观察", "",
    ]
    gain = {(r["comparator"], r["metric"]): r for r in report["paired"]}
    for model in ["resunet", "cfxnet"]:
        docs.append(f'- 相对 {NAMES[MODELS.index(model)]}，BCFX-Net 的 Dice / IoU / 中心线 F1 均值分别变化 '
                    + " / ".join(f'{gain[model, k]["mean_gain_pp"]:+.2f}' for k in ["dice", "iou", "centerline_f1_2px"])
                    + " 个百分点。")
    docs += [
        "- BCFX-Net 的 Recall 低于两个学习基线，因此正文应同时呈现精确率收益与召回率代价。",
        "- 空白场景表现不能称为背景像素准确率；全体、非空与空白结果均列在 Table S2。",
        "- 参数量只能支持模型大小比较；未测量的 FPS、推理耗时、显存、AP/AUC、真实图准确率和消融结果不补造。",
        "", "## 补充图", "",
    ]
    for name, title, _, caption in FIGURE_SPECS:
        docs += [f"### {name.split('_')[1]}：{title}", "",
                 f"![{title}](../figures/{name}.png)", "",
                 f"[矢量 PDF](../figures/{name}.pdf) · [TIFF](../figures/{name}.tif)", "", caption, ""]
    docs += ["## 补充表", "", "CSV 保存表中展示值，完整精度与场景标准差见 JSON；LaTeX 表可单独引用。", ""]
    for name, title, headers, rows, note in tables:
        docs += [f"### {title}", "",
                 f"[CSV](../../results/paper_cea/metrics_supplement/{name}.csv) · [LaTeX](metrics_{name}.tex)", "",
                 note, "", "| " + " | ".join(headers) + " |",
                 "| " + " | ".join(["---"] * len(headers)) + " |"]
        docs += ["| " + " | ".join(str(v).replace("+/-", "±") for v in row) + " |" for row in rows]
        docs.append("")
    docs += ["## 论文中如何使用", "",
             "本目录保留补充图 S2–S6、补充表 S1–S7 的历史编号；最终正文及其图号以根目录指定 PDF 为准。",
             "建议正文精确率/召回率段落引用 Figure S5，场景段落引用 Figure S4 和 Table S2/S3，稳健性讨论引用 Figure S2/S3/S6；其余明细置于补充材料。",
             "英文图注另存于 [Metrics_figure_captions.txt](Metrics_figure_captions.txt)，便于直接复制。", "",
             "当前版本重新训练的[模块消融](模块消融说明.md)单独使用补充图 S7、表 S8–S9；其新测试结果不与本页历史分数混用。", "",
             "## 重建", "", "```powershell", "python -X utf8 scripts/tools/metric_supplement.py",
             "# 可通过报告入口显式重建补充材料", "python -X utf8 scripts/04_report.py --supplementary", "```", ""]
    (PAPER / "指标补充图表.md").write_text("\n".join(docs), encoding="utf-8")
    (PAPER / "Metrics_figure_captions.txt").write_text(
        "\n\n".join(spec[3] for spec in FIGURE_SPECS) + "\n", encoding="utf-8")


def build():
    for folder in [PAPER, FIGURES, EVIDENCE]:
        folder.mkdir(parents=True, exist_ok=True)
    arrays, cases, ids, params, hashes = load()
    report = analyze(arrays, cases, params)
    report["source_sha256"] = hashes
    report["image_ids"] = ids
    report["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["figures"] = []
    tables = make_tables(report)
    write_table_files(tables)
    style()
    with PdfPages(PAPER / "metrics_supplement.pdf", metadata={
        "Title": "CottonCross - supplementary metric analysis",
        "Subject": "Archived 512-image synthetic benchmark; six metrics, five figures, seven tables",
        "Author": "CottonCross",
    }) as pdf:
        for name, _, draw, caption in FIGURE_SPECS:
            if draw is distributions:
                fig = draw(arrays, report)
            elif draw is paired_gains:
                fig = draw(arrays)
            else:
                fig = draw(report)
            fig.savefig(FIGURES / f"{name}.pdf")
            fig.savefig(FIGURES / f"{name}.png", dpi=200)
            fig.savefig(FIGURES / f"{name}.tif", dpi=1000, pil_kwargs={"compression": "tiff_lzw"})
            report["figures"].append({
                "name": name, "width_mm": fig.get_figwidth() * 25.4,
                "height_mm": fig.get_figheight() * 25.4, "tiff_dpi": 1000,
                "pdf_sha256": hashlib.sha256((FIGURES / f"{name}.pdf").read_bytes()).hexdigest(),
            })
            # Keep the chart vector-based and reserve a separate caption/footer region.
            fig.set_layout_engine(None)
            old_height = fig.get_figheight()
            fig.set_figheight(old_height + 1.35)
            for ax in fig.axes:
                pos = ax.get_position()
                ratio = old_height / fig.get_figheight()
                ax.set_position([pos.x0, .18 + pos.y0 * ratio * .97, pos.width, pos.height * ratio * .97])
            fig.text(.035, .13, textwrap.fill(caption, 113), fontsize=7.3, va="top", linespacing=1.4)
            fig.text(.965, .02, str(len(report["figures"])), ha="right", fontsize=7, color="#667680")
            pdf.savefig(fig)
            plt.close(fig)
        page = len(FIGURE_SPECS)
        for name, title, headers, rows, note in tables:
            page_rows = 12 if name == "S5_distribution" else 18 if name == "S6_paired" else 16
            for start in range(0, len(rows), page_rows):
                page += 1
                suffix = f" (part {start // page_rows + 1})" if len(rows) > page_rows else ""
                table_page(pdf, title + suffix, headers, rows[start:start+page_rows], note, page)
    report["pdf_pages"] = page
    (EVIDENCE / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_docs(report, tables)
    print(f"Verified 10 archived evaluations; wrote 5 figures, 7 tables and {page}-page metrics_supplement.pdf.")
    return report


if __name__ == "__main__":
    build()
