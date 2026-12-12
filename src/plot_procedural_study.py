# Generate white-background figures for the procedural 3D cave zero-shot study.
# Reads study_results.json and per-run training_progress.csv from src/outputs/procedural_study.
# Run from the repository root with: python -m src.plot_procedural_study

import argparse
import csv
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from src.cave_maps import BlockType
from src.procedural_caves import sample_procedural_cave


# model labels and ablation palette
# cave tiers: in_dist = training-scale procedural caves (9x6x9 to 12x7x12, 1 to 2 diamonds),
# ood = larger out-of-distribution caves (14x7x14 to 16x8x16, 2 to 3 diamonds),
# ood_xl = extra-large caves (18x8x18 to 20x8x20, 3 to 4 diamonds); easy_cave = single fixed starter cave.
# ablation ladder varies observation type, local 3d window size, and action frame under the same
# stable-baselines3 (sb3) ppo trainer on procedural in_dist caves:
#   a:  cardinal 6-action (world-fixed N/S/E/W + jump + mine) + legacy 34-dim flat feature vector
#       (earlier fixed-cave representation with coords, yaw, 3x3x3 blocks, and diamond counts)
#   b1: cardinal 6-action + unrotated 5x5x5 local voxel grid
#       (2.5d-cnn stacks 5 vertical slices x 6 channels = 30 2d maps so standard Conv2d sees 3d shape)
#   b2: cardinal 6-action + unrotated 7x5x7 local voxel grid
#   c1: egocentric 5-action (turn left/right, move forward, jump, mine) + heading-rotated 5x5x5 voxel grid
#   c2: flagship egocentric 5-action + heading-rotated 7x5x7 voxel grid
RUN_STYLES = {
    "sb3_a_cardinal_legacy": {
        "short": "A",
        "label": "SB3 A: Cardinal Legacy (34-dim)",
        "color": "#D97706",
        "linestyle": "--",
        "marker": "s",
    },
    "sb3_b_cardinal_5x5x5": {
        "short": "B1",
        "label": "SB3 B1: Cardinal 5x5x5 2.5D-CNN",
        "color": "#2563EB",
        "linestyle": "-.",
        "marker": "^",
    },
    "sb3_b_cardinal_7x5x7": {
        "short": "B2",
        "label": "SB3 B2: Cardinal 7x5x7 2.5D-CNN",
        "color": "#7C3AED",
        "linestyle": ":",
        "marker": "D",
    },
    "sb3_c_ego_5x5x5": {
        "short": "C1",
        "label": "SB3 C1: Egocentric 5x5x5 2.5D-CNN",
        "color": "#0891B2",
        "linestyle": "--",
        "marker": "v",
    },
    "sb3_c_ego_7x5x7": {
        "short": "C2",
        "label": "Flagship C2: Egocentric 7x5x7 2.5D-CNN",
        "color": "#059669",
        "linestyle": "-",
        "marker": "o",
    },
}

# short x-axis labels for all evaluated models (custom from-scratch baselines + multi-cave runs)
MODEL_SHORT_LABELS = {
    "random_cardinal": "Random",
    "scratch_q_learning": "Scratch\nQ-Learn",
    "scratch_dqn": "Scratch\nDQN",
    "scratch_reinforce": "Scratch\nREINFORCE",
    "scratch_a2c": "Scratch\nA2C",
    "scratch_ppo": "Scratch\nPPO",
    "dqn_multicave": "Multi-Cave\nDQN",
    "sb3_a_cardinal_legacy": "SB3 A\nLegacy 34d",
    "sb3_b_cardinal_5x5x5": "SB3 B1\nCard 5x5x5",
    "sb3_b_cardinal_7x5x7": "SB3 B2\nCard 7x5x7",
    "sb3_c_ego_5x5x5": "SB3 C1\nEgo 5x5x5",
    "sb3_c_ego_7x5x7": "Flagship C2\nEgo 7x5x7",
}

# subset shown in the zero-shot bar chart: random, representative fixed easy_cave baselines
# (tabular q-learning and our strongest fixed-cave neural baseline, scratch ppo),
# from-scratch dqn trained on random procedural caves (dqn_multicave), and all five sb3 ppo ablations
COMPARISON_MODEL_ORDER = [
    "random_cardinal",
    "scratch_q_learning",
    "scratch_ppo",
    "dqn_multicave",
    "sb3_a_cardinal_legacy",
    "sb3_b_cardinal_5x5x5",
    "sb3_b_cardinal_7x5x7",
    "sb3_c_ego_5x5x5",
    "sb3_c_ego_7x5x7",
]


# matplotlib style and data loading helpers

def _setup_white_style():
    """ Set white-background matplotlib defaults matching existing repo plots. """
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 1.0,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
        }
    )


def _load_progress_csv(csv_path):
    """ Read timesteps and validation metrics from a training_progress.csv file. """
    # training_progress.csv logs rates as 0 to 1 fractions, whereas study_results.json uses 0 to 100 percents;
    # multiply by 100 here so every plotting function works in 0 to 100 percentage units
    rows = []
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(
                {
                    "timesteps": float(row["timesteps"]),
                    "win_rate": float(row["win_rate"]) * 100.0,
                    "diamonds_found_pct": float(row["diamonds_found_pct"]) * 100.0,
                    "lava_death_rate": float(row["lava_death_rate"]) * 100.0,
                    "mean_reward": float(row["mean_reward"]),
                }
            )
    return rows


def _smooth_series(values, window=3):
    """ Smooth a metric series with a centered moving average. """
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    out = np.empty_like(arr)
    half = window // 2
    for idx in range(len(arr)):
        # clamp window bounds at the start and end of the series so output length stays unchanged
        lo = max(0, idx - half)
        hi = min(len(arr), idx + half + 1)
        out[idx] = float(np.mean(arr[lo:hi]))
    return out


# figure 1: validation learning curves

def plot_sb3_ablation_curves(study_dir, out_path):
    """ Plot unseen validation full-clear win rate curves across all completed SB3 PPO ablations. """
    # full-clear win means collecting every diamond in a cave without dying in lava or timing out
    _setup_white_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=260)

    # load held-out 50-cave in_dist test win rates (deterministic results) for endpoint tags
    test_win_by_model = {}
    random_in_dist_win = 6.0 # fallback if study_results.json is absent (50-cave in_dist random win rate)
    study_json = Path(study_dir) / "study_results.json"
    if study_json.exists():
        with open(study_json, "r", encoding="utf-8") as fh:
            sdata = json.load(fh)
        for row in sdata.get("results", []):
            if row.get("suite") == "procedural_in_dist":
                val = float(row["full_clear_win_pct"])
                test_win_by_model[row["model_id"]] = val
                if row["model_id"] == "random_cardinal":
                    random_in_dist_win = val

    plotted = 0
    max_m = 1.0 # minimum x-axis upper bound (in millions) if no training logs exist yet
    label_spots = []

    for run_id, style in RUN_STYLES.items():
        csv_path = Path(study_dir) / run_id / "training_progress.csv"
        if not csv_path.exists():
            continue
        rows = _load_progress_csv(csv_path)
        if not rows:
            continue

        steps_m = np.array([r["timesteps"] / 1e6 for r in rows], dtype=np.float64)
        wins = np.array([r["win_rate"] for r in rows], dtype=np.float64)
        smooth_wins = _smooth_series(wins, window=3)
        max_m = max(max_m, float(steps_m[-1]))

        # raw validation points drawn faintly behind the 3-point smoothed trend line
        ax.plot(
            steps_m,
            wins,
            color=style["color"],
            alpha=0.22,
            linewidth=1.2,
            zorder=2,
        )
        # place roughly 8 markers along each curve regardless of total eval checkpoint count
        mark_every = max(1, len(steps_m) // 8)
        ax.plot(
            steps_m,
            smooth_wins,
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=4.8,
            markevery=mark_every,
            linewidth=2.4,
            zorder=3,
        )

        # collect final held-out test win rate to place at the right end of each curve
        end_x = float(steps_m[-1])
        end_y = float(smooth_wins[-1])
        short_tag = style["short"]
        if run_id in test_win_by_model:
            tag = f"{short_tag}: {test_win_by_model[run_id]:.0f}% test"
        else:
            tag = f"{short_tag}: peak {float(np.max(wins)):.0f}%"
        label_spots.append(
            {"x": end_x, "y": end_y, "label_y": end_y, "tag": tag, "color": style["color"]}
        )
        plotted += 1

    # separate endpoint labels vertically when multiple runs stop at the same timestep (e.g. 10M)
    by_x_bucket = {}
    for spot in label_spots:
        by_x_bucket.setdefault(round(spot["x"]), []).append(spot)
    for items in by_x_bucket.values():
        items.sort(key=lambda item: item["y"])
        # enforce at least 7.5 percentage points of vertical gap between neighboring tags
        for i in range(1, len(items)):
            if items[i]["label_y"] - items[i - 1]["label_y"] < 7.5:
                items[i]["label_y"] = items[i - 1]["label_y"] + 7.5
        # if pushing upward overshoots the top of the plot (103%), shift the whole group down
        if items[-1]["label_y"] > 103.0:
            shift = items[-1]["label_y"] - 103.0
            for item in items:
                item["label_y"] -= shift
        for item in items:
            # place label slightly to the right of the final point; add a thin connector line if nudged
            y_pos = max(2.0, min(103.0, item["label_y"]))
            x_off = max_m * 0.025
            ax.annotate(
                item["tag"],
                xy=(item["x"], item["y"]),
                xytext=(item["x"] + x_off, y_pos),
                fontsize=9.2,
                fontweight="bold",
                color=item["color"],
                va="center",
                arrowprops=(
                    dict(arrowstyle="-", color=item["color"], alpha=0.45, lw=0.8)
                    if abs(y_pos - item["y"]) > 2.5
                    else None
                ),
            )

    # axis styling, random baseline reference line, legend below chart, and file save
    ax.axhline(
        random_in_dist_win,
        color="#64748B",
        linestyle=":",
        linewidth=1.3,
        label=f"Random Baseline ({random_in_dist_win:.0f}%)",
    )
    ax.set_title(
        "SB3 PPO Ablation: Unseen 3D Cave Validation Win Rate",
        fontsize=12.6,
        fontweight="bold",
        color="#0F172A",
        pad=18,
    )
    ax.text(
        0.5,
        1.02,
        "Trained on Fresh Random Procedural 3D Caves (25 Held-Out Validation Caves)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.2,
        color="#475569",
    )
    ax.set_xlabel("Training Timesteps (Millions)", fontsize=10.8, color="#1E293B")
    ax.set_ylabel("Unseen Val Full-Clear Win Rate (%)", fontsize=10.8, color="#1E293B")
    # leave extra headroom on the right (1.24x) and top (108%) for endpoint labels
    ax.set_xlim(-0.2, max_m * 1.24)
    ax.set_ylim(-3, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="both", labelsize=9.8, colors="#334155")
    ax.grid(True, linestyle="-", alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.3,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)
    return plotted


# figure 2: zero-shot comparison bar chart

def plot_zero_shot_comparison(study_json_path, out_path):
    """ Plot zero-shot win %, diamonds found %, and lava death % on in-dist and OOD 3D caves. """
    # zero-shot here means evaluating frozen weights on unseen cave layouts without retraining
    # in_dist = training-size caves (9x6x9 to 12x7x12); ood = larger out-of-distribution caves (14x7x14 to 16x8x16)
    _setup_white_style()
    with open(study_json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    # study_results.json stores deterministic evaluation rows under "results" (values already 0 to 100%)
    lookup = {}
    for row in data.get("results", []):
        lookup[(row["model_id"], row["suite"])] = row

    suites = [
        ("procedural_in_dist", "Test Set 1: 50 Unseen Same-Size Procedural Caves (9x6x9 to 12x7x12)"),
        ("procedural_ood", "Test Set 2: 50 Unseen Larger Out-of-Distribution Caves (14x7x14 to 16x8x16)"),
    ]
    req_suites = [s for s, _ in suites]
    models = [
        m for m in COMPARISON_MODEL_ORDER
        if all((m, s) in lookup for s in req_suites)
    ]
    if not models:
        raise ValueError("No complete model rows found for procedural_in_dist and procedural_ood")

    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.6), dpi=260, sharex=False)

    x = np.arange(len(models), dtype=np.float64)
    bar_w = 0.26
    labels = [MODEL_SHORT_LABELS.get(m, m) for m in models]

    metric_specs = [
        ("full_clear_win_pct", "Full-Clear Win %", "#059669", -bar_w),
        ("diamonds_found_pct", "Diamonds Found %", "#2563EB", 0.0),
        ("lava_death_pct", "Lava Death %", "#E11D48", bar_w),
    ]

    # find the first multi-cave procedural model index so we can draw a vertical divider
    # separating single-cave baselines (random + fixed easy_cave models) from multi-cave models
    multi_start = None
    multi_ids = set(RUN_STYLES.keys()) | {"dqn_multicave"}
    for idx, m in enumerate(models):
        if m in multi_ids:
            multi_start = idx
            break

    egocentric_ids = {"sb3_c_ego_5x5x5", "sb3_c_ego_7x5x7"}

    for ax, (suite_key, title) in zip(axes, suites):
        if multi_start is not None and multi_start > 0:
            # bars sit at integer x positions 0 to len(models) - 1, so the split line goes at multi_start - 0.5
            split_x = multi_start - 0.5
            ax.axvspan(-0.55, split_x, color="#F8FAFC", zorder=0)
            ax.axvspan(split_x, len(models) - 0.45, color="#F0FDF4", alpha=0.55, zorder=0)
            ax.axvline(split_x, color="#475569", linestyle="--", linewidth=1.2, zorder=2)

            # place regime banners in the 100 to 126 headroom strip above the bars
            left_mid = (-0.5 + split_x) / 2.0
            right_mid = (split_x + (len(models) - 0.5)) / 2.0
            ax.text(
                left_mid,
                114.5,
                "Random + Fixed easy_cave Baselines",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color="#475569",
                bbox=dict(boxstyle="square,pad=0.22", facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.8),
            )
            ax.text(
                right_mid,
                114.5,
                "Trained on Procedural 3D Caves (Zero-Shot)",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color="#065F46",
                bbox=dict(boxstyle="square,pad=0.22", facecolor="#ECFDF5", edgecolor="#6EE7B7", linewidth=0.8),
            )

        for key, label, color, offset in metric_specs:
            vals = [float(lookup[(m, suite_key)][key]) for m in models]
            bars = ax.bar(
                x + offset,
                vals,
                width=bar_w * 0.94,
                label=label,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
            # put numeric labels above every bar so 0% lava deaths stay visible
            for mid, bar, val in zip(models, bars, vals):
                txt = f"{val:.0f}"
                # highlight 0% lava death in green on egocentric models
                is_zero_lava_win = key == "lava_death_pct" and val == 0.0 and mid in egocentric_ids
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.8,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    fontweight="bold" if (val >= 50.0 or is_zero_lava_win) else "normal",
                    color="#059669" if is_zero_lava_win else "#0F172A",
                )

        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
        ax.set_ylabel("Rate (%)", fontsize=9.8, color="#1E293B")
        ax.set_xlim(-0.55, len(models) - 0.45)
        ax.set_ylim(0, 126)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.6, color="#0F172A", fontweight="bold")
        ax.tick_params(axis="y", labelsize=9.0, colors="#334155")
        ax.tick_params(axis="x", length=0, pad=4)
        ax.grid(axis="y", linestyle="-", alpha=0.75, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # shared top legend, figure title, and layout padding (rect reserves top 5.5% for legend/title)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=9.2,
    )
    fig.suptitle(
        "Zero-Shot Generalization & Out-of-Distribution Scaling on Procedural 3D Caves",
        fontsize=11.4,
        fontweight="bold",
        color="#0F172A",
        y=1.032,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.945], h_pad=1.6)
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)
    return len(models)


# cave top-down rendering and schematic helpers

def _render_cave_topdown_rgb(cave):
    """ Render a top-down elevation-shaded RGB preview of a 3D procedural cave. """
    # cave.grid has shape (width, height, length) = (x, y, z) with y vertical;
    # matplotlib imshow expects (rows, cols, 3) = (z, x, 3), so we index rgb[z, x]
    grid = cave.grid
    w, h, l = grid.shape
    rgb = np.zeros((l, w, 3), dtype=np.float32)

    # priority order keeps diamonds, lava, and bedrock visible in 2d regardless of elevation;
    # otherwise shade stone columns darker at higher y so terraced ledges are easy to read
    for x in range(w):
        for z in range(l):
            col = grid[x, :, z]
            if int(BlockType.DIAMOND_ORE) in col:
                rgb[z, x] = (0.06, 0.78, 0.88) # cyan diamond
            elif int(BlockType.LAVA) in col:
                rgb[z, x] = (0.95, 0.32, 0.12) # orange-red lava
            elif int(BlockType.BEDROCK) in col:
                rgb[z, x] = (0.18, 0.21, 0.26) # dark slate bedrock
            else:
                stone_ys = np.where(col == int(BlockType.STONE))[0]
                if len(stone_ys) == 0:
                    rgb[z, x] = (0.94, 0.96, 0.98) # open air column
                else:
                    top_y = int(stone_ys[-1])
                    if top_y == 0:
                        rgb[z, x] = (0.85, 0.88, 0.92) # ground floor (y=0)
                    elif top_y == 1:
                        rgb[z, x] = (0.64, 0.70, 0.78) # level-1 terrace
                    elif top_y == 2:
                        rgb[z, x] = (0.44, 0.50, 0.59) # level-2 terrace
                    else:
                        rgb[z, x] = (0.30, 0.35, 0.43) # tall stone wall or pillar
    return rgb


def _draw_box(ax, x, y, w, h, facecolor="#FFFFFF", edgecolor="#475569", lw=1.0, ls="-"):
    """ Draw a square-cornered schematic box on the canvas axes. """
    rect = patches.Rectangle(
        (x, y),
        w,
        h,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(rect)
    return rect


# figure 3: egocentric 2.5d-cnn pipeline schematic

def plot_ego_25d_cnn_pipeline(out_path, showcase_seed=200042):
    """ Draw a 4-stage schematic of the procedural 3D cave to SB3 PPO egocentric pipeline. """
    # uses three coordinate frames:
    #   1. canvas: 0 to 100 (x) by 0 to 38 (y) grid with origin at bottom-left for boxes and text
    #   2. cave_ax: normalized 0 to 1 figure coordinates embedding the top-down map inside stage 1
    #   3. inside cave_ax: voxel (x, z) indices with origin="upper" so +z (south) points downward
    # note: seed 200042 is an illustrative held-out cave, and stage 3 layer sizes match
    # Voxel25DExtractor in src/models/sb3_ppo/extractor.py
    _setup_white_style()
    cave = sample_procedural_cave(tier="in_dist", seed=showcase_seed)
    rgb = _render_cave_topdown_rgb(cave)
    w, h, l = cave.grid.shape
    sx, sy, sz = cave.spawn

    fig = plt.figure(figsize=(11.4, 3.95), dpi=220)
    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_xlim(0, 100)
    canvas.set_ylim(0, 38)
    canvas.axis("off")

    # stage column headers across the top (stages span x bands 0.8 to 21.6, 23.4 to 49.6, 51.8 to 83.4, 85.4 to 99.2)
    step_headers = [
        (11.2, "1. Procedural 3D Cave"),
        (36.5, "2. Local View + Agent Stats"),
        (67.6, "3. Custom Extractor (Ours) \u2192 SB3 PPO (Library)"),
        (92.3, "4. Model Output"),
    ]
    for cx, title in step_headers:
        canvas.text(
            cx,
            36.2,
            title,
            ha="center",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color="#0F172A",
        )

    # stage 1: top-down preview of a held-out procedural 3d cave
    _draw_box(canvas, 0.8, 1.2, 20.8, 33.2, facecolor="#FFFFFF", edgecolor="#64748B", lw=1.0)
    # normalized [left, bottom, width, height] inset inside stage 1 box
    cave_ax = fig.add_axes([0.020, 0.25, 0.184, 0.62])
    cave_ax.imshow(rgb, origin="upper", interpolation="nearest")
    # offset minor grid ticks by -0.5 so grid lines fall on cell edges around integer voxel centers
    cave_ax.set_xticks(np.arange(-0.5, w, 1), minor=True)
    cave_ax.set_yticks(np.arange(-0.5, l, 1), minor=True)
    cave_ax.grid(which="minor", color="#FFFFFF", linewidth=0.45, alpha=0.65)
    cave_ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    for sp in cave_ax.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.0)

    # dashed 7x7 local observation window centered on spawn pixel (sx, sz)
    win = patches.Rectangle(
        (sx - 3.5, sz - 3.5),
        7.0,
        7.0,
        linewidth=1.8,
        edgecolor="#1D4ED8",
        facecolor="none",
        linestyle="--",
        zorder=5,
    )
    cave_ax.add_patch(win)
    # clamp label y >= 0.25 so it stays inside the map when spawn is near the top wall
    cave_ax.text(
        sx,
        max(0.25, sz - 2.85),
        "7x7 local view",
        ha="center",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        color="#1D4ED8",
        bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="#94A3B8", linewidth=0.7),
        zorder=9,
    )
    # draw spawn dot and facing arrow (+z points downward under origin="upper")
    cave_ax.scatter([sx], [sz], s=64, color="#10B981", edgecolor="#064E3B", linewidth=1.1, zorder=6)
    cave_ax.annotate(
        "",
        xy=(sx, sz + 1.45),
        xytext=(sx, sz),
        arrowprops=dict(arrowstyle="-|>", color="#065F46", lw=1.9),
        zorder=7,
    )
    # overlay each diamond's vertical elevation (y1, y2, etc.) on the 2d top-down view
    for diam_x, diam_y, diam_z in np.argwhere(cave.grid == int(BlockType.DIAMOND_ORE)):
        cave_ax.text(
            int(diam_x),
            int(diam_z),
            f"y{int(diam_y)}",
            ha="center",
            va="center",
            fontsize=6.4,
            fontweight="bold",
            color="#0F172A",
            zorder=8,
        )

    canvas.text(
        11.2,
        6.3,
        f"Seed {showcase_seed} ({w}x{h}x{l})\nFresh random cave each episode",
        ha="center",
        va="center",
        fontsize=7.7,
        color="#1E293B",
        linespacing=1.25,
    )
    swatches = [
        (1.6, "#10B981", "Agent"),
        (6.6, "#06C7E0", "Diamond"),
        (12.9, "#F2521F", "Lava"),
        (17.2, "#64748B", "Ledge"),
    ]
    for sx_pos, col, lbl in swatches:
        canvas.add_patch(patches.Rectangle((sx_pos, 2.2), 0.9, 1.3, facecolor=col, edgecolor="none", zorder=3))
        canvas.text(sx_pos + 1.15, 2.85, lbl, fontsize=6.5, color="#334155", va="center")

    # stage 2: local 3d block grid (top) and 6 basic agent stats (bottom)
    _draw_box(canvas, 23.4, 1.2, 26.2, 33.2, facecolor="#FFFFFF", edgecolor="#64748B", lw=1.0)

    # top sub-box: 30-channel local 3d block grid (feeds the 2.5d-cnn branch)
    _draw_box(canvas, 24.3, 11.2, 24.4, 22.4, facecolor="#F0F7FF", edgecolor="#2563EB", lw=1.15)
    canvas.text(
        36.5,
        32.3,
        "Local 3D Block Grid: (30, 7, 7)",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1E3A8A",
    )
    canvas.text(
        36.5,
        30.3,
        "Forward always UP (rotates with facing)",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#1D4ED8",
    )

    # 5 vertical height slices (dy = block offset relative to the agent's foot level);
    # stagger x0 slightly to look like a stack and bold idx == 2 (dy = 0, body level)
    slice_fills = ["#EFF6FF", "#DBEAFE", "#93C5FD", "#DBEAFE", "#EFF6FF"]
    slice_edges = ["#60A5FA", "#3B82F6", "#1D4ED8", "#3B82F6", "#60A5FA"]
    slice_labels = ["dy = -2 (drop)", "dy = -1 (floor)", "dy = 0 (body)", "dy = +1 (head)", "dy = +2 (ceiling)"]
    for idx in range(5):
        y0 = 19.1 + idx * 1.9
        x0 = 25.0 + idx * 0.25
        _draw_box(
            canvas,
            x0,
            y0,
            9.9,
            1.8,
            facecolor=slice_fills[idx],
            edgecolor=slice_edges[idx],
            lw=1.2 if idx == 2 else 0.85,
        )
        canvas.text(
            x0 + 4.95,
            y0 + 0.9,
            slice_labels[idx],
            ha="center",
            va="center",
            fontsize=6.6,
            fontweight="bold" if idx == 2 else "normal",
            color="#0F172A",
        )

    # list the 6 binary channels per height slice beside the stack
    _draw_box(canvas, 36.4, 19.1, 11.7, 9.4, facecolor="#FFFFFF", edgecolor="#3B82F6", lw=0.95)
    canvas.text(
        42.25,
        27.3,
        "6 Binary 7\u00d77 Maps (0/1)",
        ha="center",
        va="center",
        fontsize=6.35,
        fontweight="bold",
        color="#1E3A8A",
    )
    canvas.text(
        42.25,
        22.9,
        "Air, Stone, Lava,\nDiamond, Bedrock,\nVisited (stood)",
        ha="center",
        va="center",
        fontsize=6.6,
        color="#1E293B",
        linespacing=1.35,
    )

    # caption summarizing how 5 heights x 6 binary channels form the (30, 7, 7) tensor
    canvas.text(
        36.5,
        15.0,
        "Each of the 5 heights gets six 7\u00d77 binary maps\n"
        "(Air, Stone, Lava, Diamond, Bedrock, Visited),\n"
        "giving (5\u00d76)\u00d77\u00d77 = 30 stacked 7\u00d77 maps for\n"
        "our 2.5D-CNN to turn into spatial features.",
        ha="center",
        va="center",
        fontsize=6.6,
        color="#1E293B",
        linespacing=1.24,
    )

    # bottom sub-box: 6 local agent stats (feeds the scalar mlp branch; global coords dropped)
    _draw_box(canvas, 24.3, 2.0, 24.4, 8.2, facecolor="#ECFDF5", edgecolor="#059669", lw=1.15)
    canvas.text(
        36.5,
        8.9,
        "6 Basic Agent Stats (No Map Coords)",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#065F46",
    )
    canvas.text(
        36.5,
        5.8,
        "facing (sin/cos yaw), height ratio,\nheadroom free?, on ground?, time used",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#1E293B",
        linespacing=1.24,
    )
    canvas.text(
        36.5,
        3.0,
        "No (x, z) or diamond coordinates given",
        ha="center",
        va="center",
        fontsize=6.8,
        style="italic",
        color="#047857",
    )

    # stage 3: custom pytorch feature extractor (left) feeding stable-baselines3 ppo heads (right)
    _draw_box(canvas, 51.8, 1.2, 31.6, 33.2, facecolor="#FFFFFF", edgecolor="#64748B", lw=1.0)

    # left dashed box: custom pytorch extractor
    _draw_box(canvas, 52.6, 2.0, 17.5, 31.6, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9, ls="--")
    canvas.text(
        61.35,
        32.3,
        "Our PyTorch Extractor",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#1D4ED8",
    )

    # spatial 2.5d-cnn branch
    _draw_box(canvas, 53.5, 21.8, 15.7, 8.8, facecolor="#EFF6FF", edgecolor="#2563EB", lw=1.15)
    canvas.text(61.35, 29.0, "2.5D-CNN (3x Conv2d 3x3)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1E3A8A")
    canvas.text(
        61.35,
        25.0,
        "Scans 30 stacked 7x7 maps\n30 \u2192 64 \u2192 64 \u2192 64 + Linear\nOutputs 192 spatial features",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#1E293B",
        linespacing=1.24,
    )

    # concat fusion block combining spatial (192) and scalar (32) outputs into 256 features
    _draw_box(canvas, 53.5, 12.5, 15.7, 6.4, facecolor="#FFFBEB", edgecolor="#D97706", lw=1.15)
    canvas.text(61.35, 17.4, "Concat Fusion (224 \u2192 256)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#92400E")
    canvas.text(
        61.35,
        14.4,
        "Joins 192 spatial + 32 body\ninto 1 shared state vector",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#1E293B",
        linespacing=1.22,
    )

    # scalar mlp branch for the 6 agent stats
    _draw_box(canvas, 53.5, 2.9, 15.7, 6.8, facecolor="#ECFDF5", edgecolor="#059669", lw=1.15)
    canvas.text(61.35, 8.2, "Small MLP (6 \u2192 32 \u2192 32)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#065F46")
    canvas.text(
        61.35,
        5.1,
        "Encodes 6 basic body stats\nOutputs 32 agent features",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#1E293B",
        linespacing=1.22,
    )

    # right dashed box: stable-baselines3 ppo actor and critic mlp heads
    _draw_box(canvas, 71.3, 2.0, 11.2, 31.6, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9, ls="--")
    canvas.text(
        76.9,
        32.3,
        "SB3 PPO (Library)",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#0F766E",
    )

    _draw_box(canvas, 72.1, 18.2, 9.6, 11.2, facecolor="#F0FDFA", edgecolor="#0D9488", lw=1.15)
    canvas.text(76.9, 27.6, "Actor Head", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#115E59")
    canvas.text(
        76.9,
        22.5,
        "MLP [128, 128]\nPicks action\nprobabilities\nfor next move",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#1E293B",
        linespacing=1.26,
    )

    _draw_box(canvas, 72.1, 4.2, 9.6, 11.2, facecolor="#F5F3FF", edgecolor="#7C3AED", lw=1.15)
    canvas.text(76.9, 13.6, "Critic Head", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#5B21B6")
    canvas.text(
        76.9,
        8.5,
        "MLP [128, 128]\nScores state\nvalue V(s) to\nguide training",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#1E293B",
        linespacing=1.26,
    )

    # internal stage 3 arrows (note: matplotlib annotate puts arrow tip in xy and tail in xytext)
    canvas.annotate("", xy=(61.35, 19.0), xytext=(61.35, 21.7), arrowprops=dict(arrowstyle="-|>", color="#2563EB", lw=1.4)) # cnn to concat
    canvas.annotate("", xy=(61.35, 12.4), xytext=(61.35, 9.8), arrowprops=dict(arrowstyle="-|>", color="#059669", lw=1.4)) # mlp to concat
    canvas.annotate("", xy=(72.0, 22.8), xytext=(69.3, 16.4), arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=1.4)) # concat to actor
    canvas.annotate("", xy=(72.0, 10.6), xytext=(69.3, 14.8), arrowprops=dict(arrowstyle="-|>", color="#7C3AED", lw=1.4)) # concat to critic

    # stage 4: 5 discrete egocentric actions (grouped by turn, move/jump, and mine)
    _draw_box(canvas, 85.4, 1.2, 13.8, 33.2, facecolor="#FFFFFF", edgecolor="#64748B", lw=1.0)
    canvas.text(
        92.3,
        32.3,
        "5 Egocentric Actions",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#0F172A",
    )
    action_specs = [
        ("0: Turn Left 90\u00b0", "#F0FDFA", "#0D9488", "#115E59"),
        ("1: Turn Right 90\u00b0", "#F0FDFA", "#0D9488", "#115E59"),
        ("2: Move Forward", "#EFF6FF", "#2563EB", "#1E3A8A"),
        ("3: Jump Up Ledge", "#EFF6FF", "#2563EB", "#1E3A8A"),
        ("4: Mine Front Block", "#FEF2F2", "#DC2626", "#991B1B"),
    ]
    for idx, (txt, bg, border, fg) in enumerate(action_specs):
        ay = 26.2 - idx * 4.55
        _draw_box(canvas, 86.3, ay, 12.0, 3.55, facecolor=bg, edgecolor=border, lw=1.05)
        canvas.text(92.3, ay + 1.78, txt, ha="center", va="center", fontsize=7.4, fontweight="bold", color=fg)

    # fast_sim = fast numpy simulator; MC 1.21 = live minecraft 1.21 via craftground (python gymnasium bridge)
    canvas.text(
        92.3,
        4.0,
        "Same weights run in\nfast_sim & MC 1.21",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#334155",
        linespacing=1.25,
    )

    # inter-stage connector arrows (xy = tip, xytext = tail)
    canvas.annotate("", xy=(23.3, 22.0), xytext=(21.7, 22.0), arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=1.6)) # cave to obs
    canvas.annotate("", xy=(53.4, 26.0), xytext=(48.8, 24.0), arrowprops=dict(arrowstyle="-|>", color="#2563EB", lw=1.7)) # voxels to cnn
    canvas.annotate("", xy=(53.4, 6.2), xytext=(48.8, 6.1), arrowprops=dict(arrowstyle="-|>", color="#059669", lw=1.7)) # stats to mlp
    canvas.annotate("", xy=(85.3, 23.8), xytext=(81.8, 23.8), arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=1.7)) # actor to actions

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# figure 4: cave-size scaling and deterministic vs stochastic comparison

def plot_scaling_and_stochastic(study_json_path, out_path):
    """ Plot zero-shot cave size scaling (in_dist to ood_xl) and greedy vs stochastic eval. """
    # compares how policies scale from training-size caves (in_dist) to larger unseen caves (ood, ood_xl)
    # and contrasts greedy vs sampled evaluation on fixed caves (fully memorizable mdp) vs unseen
    # local-view procedural caves (pomdp where partial observability causes greedy loops)
    _setup_white_style()
    with open(study_json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    det_map = {(r["model_id"], r["suite"]): r for r in data.get("results", [])}
    stoch_map = {(r["model_id"], r["suite"]): r for r in data.get("stochastic_results", [])}
    # skip generating this chart if src/procedural_study.py evaluate was run with --no-stochastic
    if not stoch_map:
        return False

    # include the extra-large ood_xl tier only if those rows exist in study_results.json
    scaling_suites = ["procedural_in_dist", "procedural_ood", "procedural_ood_xl"]
    if not any((m, "procedural_ood_xl") in det_map for m in RUN_STYLES):
        scaling_suites = ["procedural_in_dist", "procedural_ood"]

    fig, (ax_scale, ax_proto) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=260)

    # left panel: full-clear win rate across increasing cave sizes (deterministic + flagship stochastic)
    xs = np.arange(len(scaling_suites), dtype=np.float64)
    tick_labels = {
        "procedural_in_dist": "In-Dist\n9x6x9 to 12x7x12\n(1 to 2 diam)",
        "procedural_ood": "OOD\n14x7x14 to 16x8x16\n(2 to 3 diam)",
        "procedural_ood_xl": "OOD-XL\n18x8x18 to 20x8x20\n(3 to 4 diam)",
    }

    for run_id, style in RUN_STYLES.items():
        if not all((run_id, s) in det_map for s in scaling_suites):
            continue
        ys = [float(det_map[(run_id, s)]["full_clear_win_pct"]) for s in scaling_suites]
        ax_scale.plot(
            xs,
            ys,
            label=f"{style['label']} (Deterministic)",
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=5.6,
            linewidth=2.1,
            zorder=3,
        )

    flag_id = data.get("flagship_model_id", "sb3_c_ego_7x5x7")
    flag_short = RUN_STYLES.get(flag_id, {}).get("short", flag_id)
    if all((flag_id, s) in stoch_map for s in scaling_suites):
        ys_s = [float(stoch_map[(flag_id, s)]["full_clear_win_pct"]) for s in scaling_suites]
        ax_scale.plot(
            xs,
            ys_s,
            label=f"Flagship {flag_short} (Stochastic)",
            color="#047857",
            linestyle="-",
            marker="*",
            markersize=9.0,
            linewidth=2.8,
            zorder=4,
        )
        for xi, yi in zip(xs, ys_s):
            ax_scale.annotate(
                f"{yi:.0f}%",
                xy=(xi, yi),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8.4,
                fontweight="bold",
                color="#047857",
            )

    ax_scale.set_title("Zero-Shot Cave Size Scaling (50 Caves / Tier)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax_scale.set_ylabel("Full-Clear Win Rate (%)", fontsize=9.8, color="#1E293B")
    ax_scale.set_xticks(xs)
    ax_scale.set_xticklabels([tick_labels[s] for s in scaling_suites], fontsize=8.3, color="#0F172A")
    ax_scale.set_ylim(-3, 112)
    ax_scale.set_yticks([0, 20, 40, 60, 80, 100])
    ax_scale.grid(True, alpha=0.7)
    ax_scale.spines["top"].set_visible(False)
    ax_scale.spines["right"].set_visible(False)
    ax_scale.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=7.3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )

    # right panel: greedy (argmax) vs stochastic (sampled) on fixed mdp caves vs unseen pomdp caves;
    # uses scratch_ppo and scratch_a2c on easy_cave because they output stochastic action distributions
    proto_specs = [
        ("scratch_ppo", "easy_cave", "Fixed Easy\nScratch PPO"),
        ("scratch_a2c", "easy_cave", "Fixed Easy\nScratch A2C"),
        (flag_id, "procedural_in_dist", "Unseen\nIn-Dist"),
        (flag_id, "procedural_ood", "Unseen\nOOD"),
    ]
    if (flag_id, "procedural_ood_xl") in det_map and (flag_id, "procedural_ood_xl") in stoch_map:
        proto_specs.append((flag_id, "procedural_ood_xl", "Unseen\nOOD-XL"))

    valid_specs = [sp for sp in proto_specs if (sp[0], sp[1]) in det_map and (sp[0], sp[1]) in stoch_map]
    px = np.arange(len(valid_specs), dtype=np.float64)
    w_bar = 0.36
    det_vals = [float(det_map[(m, s)]["full_clear_win_pct"]) for m, s, _ in valid_specs]
    st_vals = [float(stoch_map[(m, s)]["full_clear_win_pct"]) for m, s, _ in valid_specs]

    # compute divider position from how many fixed easy_cave entries survived filtering
    n_fixed = sum(1 for _, suite, _ in valid_specs if suite == "easy_cave")
    if 0 < n_fixed < len(valid_specs):
        split_x = n_fixed - 0.5
        ax_proto.axvspan(-0.55, split_x, color="#F8FAFC", zorder=0)
        ax_proto.axvspan(split_x, len(valid_specs) - 0.45, color="#F0FDF4", alpha=0.6, zorder=0)
        ax_proto.axvline(split_x, color="#475569", linestyle="--", linewidth=1.1, zorder=2)

        left_center = (-0.5 + split_x) / 2.0
        right_center = (split_x + (len(valid_specs) - 0.5)) / 2.0
        ax_proto.text(left_center, 113.0, "Fixed MDP\n(Greedy Wins)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#475569")
        ax_proto.text(right_center, 113.0, "Unseen POMDP Caves\n(Stochastic Breaks Deadlocks)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#065F46")

    bars_det = ax_proto.bar(px - w_bar / 2.0, det_vals, width=w_bar * 0.94, label="Deterministic (Greedy)", color="#2563EB", edgecolor="white", zorder=3)
    bars_st = ax_proto.bar(px + w_bar / 2.0, st_vals, width=w_bar * 0.94, label="Stochastic (Sampled)", color="#059669", edgecolor="white", zorder=3)

    for bars in (bars_det, bars_st):
        for bar in bars:
            val = bar.get_height()
            ax_proto.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.8,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0F172A",
            )

    ax_proto.set_title("MDP vs. POMDP: Greedy vs. Stochastic Policy Eval", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax_proto.set_ylabel("Full-Clear Win Rate (%)", fontsize=9.8, color="#1E293B")
    ax_proto.set_xticks(px)
    ax_proto.set_xticklabels([lbl for _, _, lbl in valid_specs], fontsize=8.2, color="#0F172A", fontweight="bold")
    ax_proto.set_xlim(-0.55, len(valid_specs) - 0.45)
    ax_proto.set_ylim(0, 124)
    ax_proto.set_yticks([0, 20, 40, 60, 80, 100])
    ax_proto.grid(axis="y", alpha=0.7, zorder=1)
    ax_proto.spines["top"].set_visible(False)
    ax_proto.spines["right"].set_visible(False)
    ax_proto.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)
    return True


# cli entrypoint

def main():
    """ Generate all procedural study plots into the requested output directory. """
    parser = argparse.ArgumentParser(
        description="Generate procedural 3D cave study plots (run from repo root via python -m src.plot_procedural_study)."
    )
    parser.add_argument(
        "--study-dir",
        type=str,
        default="src/outputs/procedural_study",
        help="Directory holding study_results.json and SB3 run subfolders.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="src/outputs/procedural_study/plots",
        help="Directory where PNG figures are written.",
    )
    parser.add_argument(
        "--showcase-seed",
        type=int,
        default=200042,
        help="Held-out procedural cave seed displayed in the pipeline diagram.",
    )
    args = parser.parse_args()

    study_dir = Path(args.study_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline_png = out_dir / "ego_25d_cnn_pipeline.png"
    plot_ego_25d_cnn_pipeline(pipeline_png, showcase_seed=args.showcase_seed)
    print(f"Saved pipeline diagram: {pipeline_png}")

    curves_png = out_dir / "sb3_ablation_learning_curves.png"
    n_runs = plot_sb3_ablation_curves(study_dir, curves_png)
    print(f"Saved ablation learning curves ({n_runs} runs): {curves_png}")

    study_json = study_dir / "study_results.json"
    if study_json.exists():
        comp_png = out_dir / "zero_shot_generalization_comparison.png"
        n_models = plot_zero_shot_comparison(study_json, comp_png)
        print(f"Saved zero-shot comparison ({n_models} models): {comp_png}")

        scale_png = out_dir / "scaling_and_stochastic_eval.png"
        if plot_scaling_and_stochastic(study_json, scale_png):
            print(f"Saved scaling and stochastic eval plot: {scale_png}")
        else:
            print("Skipped scaling_and_stochastic_eval.png (no stochastic_results in study_results.json)")
    else:
        print(f"Skipped comparison and scaling plots (missing {study_json})")


if __name__ == "__main__":
    main()
