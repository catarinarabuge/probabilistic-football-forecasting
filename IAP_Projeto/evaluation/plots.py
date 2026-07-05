import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# ============================================================
# Editorial color palette
# ============================================================

COLORS = {
    "navy": "#264653",
    "teal": "#2A9D8F",
    "gold": "#E9C46A",
    "orange": "#F4A261",
    "coral": "#E76F51",
    "purple": "#6D597A",
    "gray": "#6C757D",
    "light_gray": "#E9ECEF",
    "dark": "#1F2933",
}

BAR_COLORS = [
    COLORS["navy"],
    COLORS["teal"],
    COLORS["gold"],
    COLORS["orange"],
    COLORS["coral"],
    COLORS["purple"],
]


# ============================================================
# Global style
# ============================================================

def set_plot_style():
    """
    Clean editorial-style matplotlib configuration.
    """
    plt.rcParams.update({
        "figure.figsize": (8.8, 5.2),
        "figure.dpi": 130,
        "savefig.dpi": 300,

        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.20,
        "grid.linestyle": "-",

        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,

        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,

        "legend.frameon": False,
        "legend.fontsize": 10.5,

        "font.size": 11,
    })


def _repeated_palette(n):
    """
    Return a color list of length n by repeating the editorial palette.
    """
    return (BAR_COLORS * ((n // len(BAR_COLORS)) + 1))[:n]


def _annotate_bars(ax, fmt="{:.0f}", padding=3):
    """
    Add value labels above bars.
    """
    for bar in ax.patches:
        height = bar.get_height()

        if np.isnan(height):
            continue

        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, padding),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=COLORS["dark"],
        )


# ============================================================
# Exploratory plots
# ============================================================

def plot_target_distribution(df):
    """
    Plot the distribution of the target variable.
    """
    set_plot_style()

    counts = df["result"].value_counts().sort_index()

    outcome_colors = {
        "A": COLORS["navy"],
        "D": COLORS["teal"],
        "H": COLORS["gold"],
    }

    fig, ax = plt.subplots()

    ax.bar(
        counts.index.astype(str),
        counts.values,
        color=[outcome_colors.get(x, COLORS["gray"]) for x in counts.index],
    )

    ax.set_xlabel("Match result")
    ax.set_ylabel("Number of matches")
    ax.set_title("Distribution of Match Results")

    _annotate_bars(ax)

    plt.tight_layout()
    plt.show()

    return counts


def plot_feature_distributions(df, features):
    """
    Plot distributions for categorical/discretized features.
    """
    set_plot_style()

    for col in features:
        counts = df[col].astype(str).value_counts()
        colors = _repeated_palette(len(counts))

        fig, ax = plt.subplots(figsize=(9.5, 5.0))

        ax.bar(
            counts.index.astype(str),
            counts.values,
            color=colors,
        )

        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.set_title(f"Distribution of {col}")

        ax.tick_params(axis="x", rotation=30)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")

        _annotate_bars(ax)

        plt.tight_layout()
        plt.show()


def plot_odds_distribution(df):
    """
    Plot the distribution of home, draw and away odds.
    """
    set_plot_style()

    fig, ax = plt.subplots(figsize=(9, 5.2))

    ax.hist(
        df["h_odds"],
        bins=35,
        alpha=0.65,
        label="Home odds",
        color=COLORS["teal"],
        edgecolor="white",
        linewidth=0.5,
    )

    ax.hist(
        df["d_odds"],
        bins=35,
        alpha=0.55,
        label="Draw odds",
        color=COLORS["gold"],
        edgecolor="white",
        linewidth=0.5,
    )

    ax.hist(
        df["a_odds"],
        bins=35,
        alpha=0.55,
        label="Away odds",
        color=COLORS["coral"],
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_xlabel("Decimal odds")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Betting Odds")
    ax.legend()

    plt.tight_layout()
    plt.show()


# ============================================================
# Classification plots
# ============================================================

def plot_confusion_matrix(model, X, y):
    """
    Plot confusion matrix for a trained classifier.
    """
    set_plot_style()

    preds = model.predict(X)
    labels = list(model.classes_)

    cm = confusion_matrix(y, preds, labels=labels)

    fig, ax = plt.subplots(figsize=(7.5, 6.2))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels,
    )

    disp.plot(
        values_format="d",
        cmap="YlGnBu",
        colorbar=True,
        ax=ax,
    )

    ax.set_title("Confusion Matrix — Naive Bayes", pad=16)
    ax.grid(False)

    plt.tight_layout()
    plt.show()


def plot_confidence(model, X):
    """
    Plot distribution of maximum predicted probability.
    """
    set_plot_style()

    probs = model.predict_proba(X)
    max_probs = np.max(probs, axis=1)

    fig, ax = plt.subplots()

    ax.hist(
        max_probs,
        bins=28,
        color=COLORS["teal"],
        edgecolor="white",
        linewidth=0.8,
    )

    mean_confidence = np.mean(max_probs)

    ax.axvline(
        mean_confidence,
        color=COLORS["coral"],
        linestyle="--",
        linewidth=2,
        label=f"Mean confidence = {mean_confidence:.2f}",
    )

    ax.set_xlabel("Maximum predicted probability")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Model Confidence Scores")
    ax.legend()

    plt.tight_layout()
    plt.show()


# ============================================================
# Conformal prediction plots
# ============================================================

def plot_conformal_sizes(prediction_sets):
    """
    Plot the distribution of conformal prediction set sizes.
    """
    set_plot_style()

    sizes = np.array([len(s) for s in prediction_sets])
    unique_sizes = sorted(set(sizes))

    counts = {size: np.sum(sizes == size) for size in unique_sizes}

    fig, ax = plt.subplots()

    colors = [COLORS["teal"], COLORS["gold"], COLORS["coral"], COLORS["purple"]]

    ax.bar(
        list(counts.keys()),
        list(counts.values()),
        color=colors[:len(counts)],
        width=0.65,
    )

    ax.set_xticks(unique_sizes)
    ax.set_xlabel("Prediction set size")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Conformal Prediction Set Sizes")

    _annotate_bars(ax)

    plt.tight_layout()
    plt.show()


# ============================================================
# Reject option plots
# ============================================================

def plot_reject_analysis(decisions):
    """
    Plot accepted vs rejected predictions.
    """
    set_plot_style()

    decisions = np.array(decisions)

    reject_count = np.sum(decisions == "REJECT")
    accept_count = len(decisions) - reject_count

    labels = ["Accepted", "Rejected"]
    values = [accept_count, reject_count]

    fig, ax = plt.subplots()

    ax.bar(
        labels,
        values,
        color=[COLORS["teal"], COLORS["coral"]],
    )

    ax.set_ylabel("Number of predictions")
    ax.set_title("Reject Option Analysis")

    _annotate_bars(ax)

    plt.tight_layout()
    plt.show()


# ============================================================
# Utility plots
# ============================================================

def plot_ev_distribution(utility_df):
    """
    Plot distribution of the best expected value per match.
    """
    set_plot_style()

    fig, ax = plt.subplots()

    ax.hist(
        utility_df["best_ev"],
        bins=35,
        color=COLORS["purple"],
        edgecolor="white",
        linewidth=0.8,
    )

    mean_ev = utility_df["best_ev"].mean()

    ax.axvline(
        0,
        color=COLORS["coral"],
        linestyle="--",
        linewidth=2,
        label="EV = 0",
    )

    ax.axvline(
        mean_ev,
        color=COLORS["gold"],
        linestyle="-",
        linewidth=2,
        label=f"Mean EV = {mean_ev:.2f}",
    )

    ax.set_xlabel("Best expected value")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Best Expected Value")
    ax.legend()

    plt.tight_layout()
    plt.show()


def plot_model_vs_market(utility_df, outcome="H"):
    """
    Plot model probability against market implied probability.
    """
    set_plot_style()

    outcome_colors = {
        "H": COLORS["teal"],
        "D": COLORS["gold"],
        "A": COLORS["coral"],
    }

    fig, ax = plt.subplots(figsize=(7.2, 6.2))

    ax.scatter(
        utility_df[f"market_prob_{outcome}"],
        utility_df[f"model_prob_{outcome}"],
        alpha=0.28,
        s=28,
        color=outcome_colors.get(outcome, COLORS["navy"]),
        edgecolors="none",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color=COLORS["gray"],
        linewidth=1.4,
        label="Perfect agreement",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xlabel(f"Market implied probability — {outcome}")
    ax.set_ylabel(f"Model predicted probability — {outcome}")
    ax.set_title(f"Model vs Market Probability — Outcome {outcome}")
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.show()


# ============================================================
# Model comparison plots
# ============================================================

def plot_model_comparison(comparison_df):
    """
    Plot model comparison for all evaluation metrics using clean bar charts.

    Bars start at zero to avoid visually exaggerating small differences.
    Exact metric values are displayed above each bar.
    """
    set_plot_style()

    metrics = [
        "accuracy",
        "log_loss",
        "brier_score_multiclass",
    ]

    pretty_names = {
        "accuracy": "Accuracy",
        "log_loss": "Log Loss",
        "brier_score_multiclass": "Multiclass Brier Score",
    }

    interpretation = {
        "accuracy": "Higher is better",
        "log_loss": "Lower is better",
        "brier_score_multiclass": "Lower is better",
    }

    y_limits = {
        "accuracy": (0, 0.65),
        "log_loss": (0, 1.20),
        "brier_score_multiclass": (0, 0.70),
    }

    for metric in metrics:
        colors = _repeated_palette(len(comparison_df))

        fig, ax = plt.subplots(figsize=(9, 5))

        bars = ax.bar(
            comparison_df["model"].astype(str),
            comparison_df[metric],
            color=colors,
        )

        ax.set_ylabel(pretty_names.get(metric, metric))
        ax.set_title(
            f"Model Comparison — {pretty_names.get(metric, metric)} "
            f"({interpretation.get(metric, '')})"
        )

        ax.set_ylim(y_limits.get(metric, (0, comparison_df[metric].max() * 1.15)))

        ax.tick_params(axis="x", rotation=20)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")

        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                color=COLORS["dark"],
            )

        plt.tight_layout()
        plt.show()


# ============================================================
# Bayesian Network plot
# ============================================================

def plot_bayesian_network_structure(model):
    """
    Plot a Bayesian Network structure using a clean manual layout.
    """
    import networkx as nx
    from matplotlib.lines import Line2D

    set_plot_style()

    G = nx.DiGraph()
    G.add_edges_from(model.edges())

    manual_pos = {
        "ht_form": (-3.0, 1.8),
        "at_form": (-3.0, 0.6),
        "joint_attack": (-3.0, -0.6),
        "h2h_dominance": (-2.7, -1.8),
        "odds_favorite": (0.0, 0.0),
        "result": (3.0, 0.0),
    }

    if all(node in manual_pos for node in G.nodes()):
        pos = manual_pos
    else:
        pos = nx.spring_layout(G, seed=42)

    node_colors = []
    for node in G.nodes():
        if node == "result":
            node_colors.append(COLORS["coral"])
        elif node == "odds_favorite":
            node_colors.append(COLORS["gold"])
        else:
            node_colors.append(COLORS["teal"])

    # Labels with line breaks so they fit inside the circles
    labels = {
        "ht_form": "ht\nform",
        "at_form": "at\nform",
        "joint_attack": "joint\nattack",
        "h2h_dominance": "h2h\ndominance",
        "odds_favorite": "odds\nfavorite",
        "result": "result",
    }

    plt.figure(figsize=(14, 7))

    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=node_colors,
        node_size=4200,
        edgecolors=COLORS["dark"],
        linewidths=1.4,
    )

    nx.draw_networkx_labels(
        G,
        pos,
        labels=labels,
        font_size=10,
        font_weight="bold",
        font_color="black",
        verticalalignment="center",
        horizontalalignment="center",
    )

    edges_to_market = [
        edge for edge in G.edges()
        if edge[1] == "odds_favorite"
    ]

    edges_to_result = [
        edge for edge in G.edges()
        if edge[1] == "result"
    ]

    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=edges_to_market,
        arrows=True,
        arrowsize=22,
        arrowstyle="-|>",
        edge_color="#333333",
        width=1.25,
        connectionstyle="arc3,rad=0.12",
    )

    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=edges_to_result,
        arrows=True,
        arrowsize=22,
        arrowstyle="-|>",
        edge_color="#333333",
        width=1.25,
        connectionstyle="arc3,rad=-0.08",
    )

    legend_elements = [
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            label="Domain variables",
            markerfacecolor=COLORS["teal"],
            markeredgecolor=COLORS["dark"],
            markersize=14,
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            label="Market variable",
            markerfacecolor=COLORS["gold"],
            markeredgecolor=COLORS["dark"],
            markersize=14,
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            label="Target variable",
            markerfacecolor=COLORS["coral"],
            markeredgecolor=COLORS["dark"],
            markersize=14,
        ),
    ]

    plt.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        frameon=False,
    )

    plt.title("Manual Bayesian Network Structure", fontsize=16, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.show()