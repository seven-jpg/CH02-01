"""Render one report figure per experiment with a non-interactive backend."""
from __future__ import annotations

from io import BytesIO

from src.contracts.m4 import ContractError
from src.evaluation.m4 import ADAPTIVE_FUSION, FIXED_FUSION


LABELS = {
    "text_web_none": "Text + Web",
    "vision_web_none": "Image + Web",
    "vision_fusion_none": "Image + Fusion",
    "vision_adaptive_none": "Adaptive fusion",
    "vision_fusion_full": "Full history",
    "vision_fusion_summary": "Summary",
    "vision_fusion_window2": "Last two turns",
}
TEAL, GOLD = "#007b78", "#d77828"
VARIANT_LABELS = {"clean": "Clean", "blur": "Blur", "blur_strong": "Strong blur",
                  "low_light": "Low light", "low_light_strong": "Strong low light", "occlusion": "Occlusion"}


def quality(ax, analysis, metric, groups, labels):
    scopes = ["all", "turns_2_plus"] if analysis["experiment_id"] == "exp2" else ["all"]
    multiplier = 100 if metric == "accuracy" else 1
    for index, scope in enumerate(scopes):
        data = analysis["scopes"][scope]["groups"]
        stats = [data[name][metric] for name in groups]
        values = [0 if value is None else value * multiplier for value in stats]
        name = "All turns" if scope == "all" else "Turn 2 onward"
        positions = [i + (index - 0.5) * 0.35 if len(scopes) == 2 else i for i in range(len(groups))]
        bars = ax.bar(positions, values, width=0.34 if len(scopes) == 2 else 0.52,
                      color=(TEAL, GOLD)[index], label=f"{name} (N={data[groups[0]]['expected']}/group)")
        label_format = "{:.1f}%" if metric == "accuracy" else "{:.3f}"
        value_labels = []
        for group, value in zip(groups, stats):
            label = "NA" if value is None else label_format.format(value * multiplier)
            if data[group]["scored"] < data[group]["expected"]:
                label += f" (n={data[group]['scored']})"
            value_labels.append(label)
        ax.bar_label(bars, labels=value_labels, fontsize=8, padding=3)
    ax.set_title("Accuracy (%)" if metric == "accuracy" else "Truthfulness (mean score)", loc="left")
    ax.set_xticks(range(len(groups)), labels)
    ax.axhline(0, color="#566572", linewidth=0.8)
    ax.margins(y=0.20)
    if len(scopes) == 2 and metric == "accuracy":
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.margins(y=0.43)


def cost(ax, usage, groups, labels, field):
    def total(group, kind, component):
        data = usage[group][kind]
        names = ("input_tokens", "output_tokens") if component == "tokens" else ("neurons",)
        fields = [data[name]["total"] for name in names]
        return sum(fields) if all(value is not None for value in fields) else None

    divisor = 1000 if field == "tokens" else 1
    answers = [total(group, "answers", field) for group in groups]
    summaries = [total(group, "summaries", field) for group in groups]
    answer_values = [(value or 0) / divisor for value in answers]
    summary_values = [(value or 0) / divisor for value in summaries]
    ax.bar(labels, answer_values, color=TEAL, label="Answer generation", width=0.55)
    bars = ax.bar(labels, summary_values, bottom=answer_values, color=GOLD, label="Summary generation", width=0.55)
    ax.bar_label(bars, labels=["NA" if a is None or s is None else f"{(a + s) / divisor:,.1f}"
                             for a, s in zip(answers, summaries)], padding=3, fontsize=8)
    ax.set_title("Generation tokens (thousands)" if field == "tokens" else "Cloudflare compute (Neurons)",
                 loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.margins(y=0.30)


def deltas(ax, pairs, metric, *, show_labels):
    from matplotlib.ticker import MaxNLocator

    labels = ["+ Image and fusion", "+ Full history", "Full → Summary", "Full → Last two"]
    factor = 100 if metric == "accuracy" else 1
    values = [pair[metric + "_delta"] for pair in pairs]
    scaled = [(value or 0) * factor for value in values]
    bars = ax.barh(range(len(labels)), scaled, color=[TEAL if value >= 0 else GOLD for value in scaled],
                   height=0.54)
    label_format = "{:+.2f}" if metric == "accuracy" else "{:+.3f}"
    ax.bar_label(bars, labels=["NA" if value is None else label_format.format(value * factor)
                              for value in values], padding=4, fontsize=9)
    ax.set_yticks(range(len(labels)), [f"{label}  (n={pair['common_scored']})"
                                    for label, pair in zip(labels, pairs)])
    ax.invert_yaxis()
    ax.set_title("Accuracy change (percentage points)" if metric == "accuracy" else "Truthfulness change",
                 loc="left")
    ax.axvline(0, color="#566572", linewidth=0.8)
    ax.margins(x=0.22)
    lower, upper = ax.get_xlim()
    ax.set_xlim(lower, max(upper, 0.12 * (upper - lower)))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    if not show_labels:
        ax.tick_params(axis="y", left=False, labelleft=False)


def robustness(ax, analysis, metric, variants, labels):
    factor = 100 if metric == "accuracy" else 1
    for condition, color in zip(analysis["conditions"], (TEAL, GOLD)):
        pairs = analysis["perturbation_pairs"][condition]
        points = [pairs[variant][metric + "_delta"] for variant in variants]
        values = [float("nan") if point is None else point * factor for point in points]
        ax.plot(labels, values, "o-", color=color, label=LABELS[condition])
    ax.axhline(0, color="#566572", linewidth=0.8)
    ax.set_title("Accuracy change (pp)" if metric == "accuracy" else "Truthfulness change", loc="left")
    ax.tick_params(axis="x", labelrotation=18)
    ax.legend(frameon=False, fontsize=8)


def adaptive_quality(axes, analysis):
    variants = analysis["variants"]
    pairs = [analysis["scopes"]["variant/" + variant]["pairs"][0] for variant in variants]
    metrics_by_condition = [{pair["from"]: pair["first"], pair["to"]: pair["second"]} for pair in pairs]
    labels = [f"{VARIANT_LABELS[variant]}\n{analysis['adaptive'][variant]['triggered']}/{pair['expected']}"
              for variant, pair in zip(variants, pairs)]
    counts = [pair["common_scored"] for pair in pairs]
    if any(count != pair["expected"] for count, pair in zip(counts, pairs)):
        labels = [f"{label}\nscored: {count}" for label, count in zip(labels, counts)]
    axes[0].figure.supxlabel("Counts below each version show how often the adaptive rule triggered.", fontsize=9)
    for ax, metric, factor, title in zip(axes, ("accuracy", "truthfulness"), (100, 1),
                                         ("Accuracy (%)", "Truthfulness (mean score)")):
        for condition, label, style, color in ((FIXED_FUSION, "Fixed fusion", "o-", TEAL),
                                               (ADAPTIVE_FUSION, "Adaptive fusion", "s--", GOLD)):
            values = [metrics[condition][metric] for metrics in metrics_by_condition]
            ax.plot(range(len(labels)), [float("nan") if value is None else value * factor for value in values],
                    style, color=color, label=label)
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)


def render(analysis, path):
    if path.exists():
        raise ContractError("Choose a new path for the comparison PNG")

    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise ContractError(
            "Plotting requires Matplotlib. Run python -m pip install matplotlib or use --no-plot."
        ) from exc
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    experiment = analysis["experiment_id"]
    groups = analysis["conditions"]
    labels = [LABELS[group] for group in groups]
    if experiment == "exp1" and analysis.get("web_query_uses_image"):
        labels[0] = "No image sent + Web"
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelcolor": "#263746",
                         "xtick.color": "#263746", "ytick.color": "#263746", "font.size": 10}):
        figure_size = {"exp2": (11, 7.0), "exp6": (12.5, 4.0)}.get(experiment, (11, 3.6))
        fig, axes = plt.subplots(2 if experiment == "exp2" else 1, 2,
                                 figsize=figure_size,
                                 layout="constrained")
        if experiment == "exp6":
            fig.suptitle("Experiment 6 | Fixed and adaptive fusion on paired questions", fontweight="bold")
            adaptive_quality(axes, analysis)
        elif experiment == "exp4":
            fig.suptitle("Experiment 4 | Paired change from clean images", fontweight="bold")
            variants = [variant for variant in analysis["variants"] if variant != "clean"]
            counts = [[analysis["perturbation_pairs"][group][variant]["common_scored"] for group in groups]
                      for variant in variants]
            labels = [VARIANT_LABELS[variant] for variant in variants]
            if len({count for pair in counts for count in pair}) == 1:
                caption = f"Each point uses {counts[0][0]} questions scored on both image versions."
            else:
                labels = [f"{label}\nn=" + " / ".join(map(str, pair)) for label, pair in zip(labels, counts)]
                caption = "Counts show questions scored on both image versions, in legend order."
            fig.supxlabel(caption, fontsize=9)
            for ax, metric in zip(axes, ("accuracy", "truthfulness")):
                robustness(ax, analysis, metric, variants, labels)
        elif experiment == "exp3":
            fig.suptitle("Experiment 3 | Ablation on the same multi-turn questions", fontweight="bold")
            for ax, metric in zip(axes, ("accuracy", "truthfulness")):
                deltas(ax, analysis["scopes"]["all"]["pairs"], metric, show_labels=metric == "accuracy")
        else:
            titles = {"exp1": "Experiment 1 | Image and retrieval contributions",
                      "exp2": "Experiment 2 | Answer quality and generation cost",
                      "exp5": "Experiment 5 | " + analysis.get("manifest_role", "").replace("_", " ")}
            title = titles[experiment]
            fig.suptitle(title, fontweight="bold")
            if experiment == "exp2":
                labels[0] = "No history"
            else:
                expected = analysis["scopes"]["all"]["groups"][groups[0]]["expected"]
                caption = f"Expected questions per condition: {expected}"
                if experiment == "exp1" and analysis.get("web_query_uses_image"):
                    caption += "  |  Web retrieval uses image cues."
                fig.supxlabel(caption, fontsize=9)
            for ax, metric in zip(axes.flat, ("accuracy", "truthfulness")):
                quality(ax, analysis, metric, groups, labels)
            if experiment == "exp2":
                for ax, field in zip(axes[1], ("tokens", "neurons")):
                    cost(ax, analysis["generation_usage"]["all"], groups, labels, field)
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=180)
        plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(buffer.getvalue())
