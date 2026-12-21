"""Build the static V1 classifier results page from the committed CSVs in data/.

Usage:
    uv sync --only-group pages
    uv run --no-sync python pages/v1/build.py --out pages/v1/_site
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from plotly.offline import get_plotlyjs

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LAUNCH_URL = "https://datamermaid.org/documentation/image-classification-model-explained"
BETA_URL = "https://ircaldwell.github.io/mermaid_image_class/"

V1_COLOR = "#257de0"
BETA_COLOR = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
BLUES = [
    [0.0, "#ffffff"],
    [0.05, "#cce3fd"],
    [0.25, "#84b9f3"],
    [0.5, "#338ced"],
    [0.75, "#1b64be"],
    [1.0, "#0e3d7e"],
]
MODELS = {"v1": ("V1", V1_COLOR), "beta": ("Beta", BETA_COLOR)}
PLOT_CONFIG = {"displaylogo": False, "responsive": True}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv", keep_default_na=False, na_values=[""])


def layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    kw.setdefault("margin", {"l": 10, "r": 10, "t": 30, "b": 10})
    kw.setdefault("legend", {"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0})
    fig.update_layout(
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif", "size": 13, "color": INK},
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
        **kw,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=INK_2, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=INK_2, automargin=True)
    return fig


def html(fig: go.Figure, div_id: str) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id, config=PLOT_CONFIG)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def category_f1_chart(cat: pd.DataFrame, div_id: str) -> str:
    cat = cat.sort_values("v1_f1")
    fig = go.Figure()
    for m, (name, color) in reversed(MODELS.items()):
        fig.add_bar(
            y=cat.category,
            x=100 * cat[f"{m}_f1"],
            name=name,
            orientation="h",
            marker_color=color,
            hovertemplate="%{y}<br>" + name + " F1 %{x:.1f}%<extra></extra>",
        )
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.1, legend_traceorder="reversed")
    fig.update_xaxes(title="F1 (%)", range=[0, 100], zeroline=False)
    return html(layout(fig, 460), div_id)


def cover_bias_chart(cat: pd.DataFrame) -> str:
    cat = cat.sort_values("v1_bias")
    fig = go.Figure()
    for m, (name, color) in reversed(MODELS.items()):
        fig.add_bar(
            y=cat.category,
            x=100 * cat[f"{m}_bias"],
            name=name,
            orientation="h",
            marker_color=color,
            hovertemplate="%{y}<br>" + name + " %{x:+.2f} percentage points<extra></extra>",
        )
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.1, legend_traceorder="reversed")
    fig.update_xaxes(
        title="Predicted cover minus true cover (percentage points)",
        zeroline=True,
        zerolinecolor=INK_2,
    )
    return html(layout(fig, 460), "cover-bias")


def confusion_chart(
    conf: pd.DataFrame, div_id: str, height: int, order: list[str], width: int | None = None
) -> str:
    """Row-normalised heatmap with a V1/Beta toggle; rows are true labels.

    With `width`, the chart has a fixed size and labels every row and column.
    """
    fig = go.Figure()
    cols = [*order, "No V1 equivalent"] if (conf.predicted == "No V1 equivalent").any() else order
    for i, (m, (name, _)) in enumerate(MODELS.items()):
        z = (
            conf[conf.model == m]
            .pivot_table(index="true", columns="predicted", values="share", aggfunc="sum")
            .reindex(index=order, columns=cols)
            .fillna(0.0)
        )
        fig.add_heatmap(
            z=100 * z.to_numpy(),
            x=cols,
            y=order,
            colorscale=BLUES,
            zmin=0,
            zmax=100,
            visible=i == 0,
            colorbar={"ticksuffix": "%", "thickness": 12},
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{z:.1f}% of true points<extra>"
            + name
            + "</extra>",
            xgap=1,
            ygap=1,
        )
    fig.update_layout(
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "x": 0,
                "y": 1.0,
                "xanchor": "left",
                "yanchor": "bottom",
                "showactive": True,
                "buttons": [
                    {
                        "label": name,
                        "method": "update",
                        "args": [{"visible": [k == m for k in MODELS]}],
                    }
                    for m, (name, _) in MODELS.items()
                ],
            }
        ]
    )
    fig.update_yaxes(autorange="reversed", title="True label", showgrid=False)
    fig.update_xaxes(title="Predicted label", tickangle=-60, showgrid=False)
    if width is not None:
        fig.update_yaxes(tickmode="array", tickvals=order, tickfont={"size": 10})
        fig.update_xaxes(tickmode="array", tickvals=cols, tickfont={"size": 10})
        fig.update_layout(width=width, autosize=False)
    return html(layout(fig, height, margin={"l": 10, "r": 10, "t": 50, "b": 10}), div_id)


def per_label_chart(labels: pd.DataFrame) -> str:
    """V1 F1 per label, grouped by top-level category, with Beta where Beta has the label."""
    labels = labels.sort_values(["top_level", "v1_f1"], ascending=[False, True])
    y = [labels.top_level.tolist(), labels.label.tolist()]
    fig = go.Figure()
    fig.add_bar(
        y=y,
        x=100 * labels.v1_f1,
        name="V1",
        orientation="h",
        marker_color=V1_COLOR,
        customdata=labels[["points", "v1_precision", "v1_recall"]].to_numpy(),
        hovertemplate="%{y}<br>V1 F1 %{x:.1f}%, precision %{customdata[1]:.0%}, "
        "recall %{customdata[2]:.0%}<br>%{customdata[0]:,} held-out points<extra></extra>",
    )
    shared = labels.beta_can_predict.astype(bool)
    fig.add_scatter(
        y=[labels.top_level[shared].tolist(), labels.label[shared].tolist()],
        x=100 * labels.beta_f1[shared],
        name="Beta (labels Beta can predict)",
        mode="markers",
        marker={
            "color": BETA_COLOR,
            "size": 9,
            "symbol": "diamond",
            "line": {"color": "#ffffff", "width": 2},
        },
        hovertemplate="%{y}<br>Beta F1 %{x:.1f}%<extra></extra>",
    )
    fig.update_xaxes(title="F1 on unseen CoralNet sources (%)", range=[0, 100], side="top")
    fig.update_yaxes(tickfont={"size": 11}, range=[-0.5, len(labels) - 0.5])
    legend = {"orientation": "h", "x": 0, "y": 0, "yanchor": "top"}
    return html(layout(fig, 22 * len(labels) + 120, bargap=0.25, legend=legend), "label-f1")


def source_scatter(src: pd.DataFrame) -> str:
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 100],
        y=[0, 100],
        mode="lines",
        line={"color": INK_2, "dash": "dot", "width": 1},
        hoverinfo="skip",
        showlegend=False,
    )
    fig.add_scatter(
        x=100 * src.beta_category_accuracy,
        y=100 * src.v1_category_accuracy,
        mode="markers",
        name="Held-out CoralNet source",
        marker={
            "color": V1_COLOR,
            "size": 8 + 14 * (src.points / src.points.max()) ** 0.5,
            "opacity": 0.75,
            "line": {"color": "#ffffff", "width": 2},
        },
        customdata=src[["source_id", "name", "points"]].to_numpy(),
        hovertemplate="%{customdata[1]} (source %{customdata[0]})<br>V1 %{y:.1f}%, Beta %{x:.1f}%"
        "<br>%{customdata[2]:,} points<extra></extra>",
        showlegend=False,
    )
    fig.update_xaxes(title="Beta category accuracy (%)", range=[0, 100])
    fig.update_yaxes(title="V1 category accuracy (%)", range=[0, 100])
    fig.add_annotation(x=12, y=95, text="V1 better", showarrow=False, font={"color": INK_2})
    fig.add_annotation(x=88, y=5, text="Beta better", showarrow=False, font={"color": INK_2})
    return html(layout(fig, 520), "source-scatter")


def mappable(df: pd.DataFrame) -> pd.Series:
    """Rows with a usable location; CoralNet uses latitude 90 as a placeholder."""
    return df.latitude.notna() & (df.latitude.abs() < 90)


def source_map(train: pd.DataFrame, hold: pd.DataFrame) -> str:
    train = train[mappable(train)]
    fig = go.Figure()
    fig.add_scattergeo(
        lat=train.latitude,
        lon=train.longitude,
        name="Training source",
        marker={
            "color": V1_COLOR,
            "size": 6,
            "opacity": 0.7,
            "line": {"color": "#ffffff", "width": 1},
        },
        customdata=train[["source_id", "name", "training_points"]].to_numpy(),
        hovertemplate="%{customdata[1]} (source %{customdata[0]})<br>%{customdata[2]:,} training points"
        "<extra></extra>",
    )
    fig.add_scattergeo(
        lat=hold.latitude,
        lon=hold.longitude,
        name="Held-out source",
        marker={
            "color": BETA_COLOR,
            "size": 8,
            "symbol": "diamond",
            "line": {"color": "#ffffff", "width": 1},
        },
        customdata=hold[["source_id", "name", "points"]].to_numpy(),
        hovertemplate="%{customdata[1]} (source %{customdata[0]})<br>%{customdata[2]:,} held-out points"
        "<extra></extra>",
    )
    fig.update_geos(
        projection_type="natural earth",
        showland=True,
        landcolor="#f2f2f2",
        showcountries=True,
        countrycolor="#d9d9d9",
        coastlinecolor="#bfbfbf",
        showocean=True,
        oceancolor="#ffffff",
    )
    return html(layout(fig, 480), "source-map")


def training_labels_chart(tl: pd.DataFrame) -> str:
    tl = tl.sort_values(["top_level", "training_points"], ascending=[False, True])
    y = [tl.top_level.tolist(), tl.label.tolist()]
    fig = go.Figure()
    for col, name, color in (
        ("coralnet_points", "CoralNet", V1_COLOR),
        ("mermaid_points", "MERMAID", BETA_COLOR),
    ):
        fig.add_bar(
            y=y,
            x=tl[col],
            name=name,
            orientation="h",
            marker_color=color,
            marker_line={"color": "#ffffff", "width": 1},
            hovertemplate=name + " %{x:,} points<extra></extra>",
        )
    fig.update_layout(barmode="stack", bargap=0.25, hovermode="y unified")
    fig.update_xaxes(title="Points used in training (train + reference + validation)", side="top")
    fig.update_yaxes(tickfont={"size": 11}, range=[-0.5, len(tl) - 0.5])
    legend = {"orientation": "h", "x": 0, "y": 0, "yanchor": "top", "traceorder": "normal"}
    return html(layout(fig, 22 * len(tl) + 120, legend=legend), "training-labels")


def score_hist_chart(sh: pd.DataFrame) -> str:
    fig = go.Figure()
    for m, (name, color) in MODELS.items():
        d = sh[sh.model == m]
        fig.add_bar(
            x=d.bin_lo + 0.005,
            y=100 * d.share,
            name=name,
            marker_color=color,
            opacity=0.8,
            hovertemplate="Top score %{x:.2f}<br>" + name + " %{y:.1f}% of points<extra></extra>",
        )
    fig.update_layout(barmode="overlay", bargap=0.05)
    fig.add_vline(x=0.834, line={"color": INK_2, "dash": "dot", "width": 1})
    fig.add_annotation(
        x=0.834,
        y=1,
        yref="paper",
        text="V1 maximum 0.834",
        showarrow=False,
        xanchor="right",
        font={"color": INK_2},
    )
    fig.update_xaxes(title="Top-1 score", range=[0, 1])
    fig.update_yaxes(title="% of held-out points")
    return html(layout(fig, 360), "score-hist")


def reliability_chart(bins: pd.DataFrame, kind: str, div_id: str) -> str:
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 100],
        y=[0, 100],
        mode="lines",
        line={"color": INK_2, "dash": "dot", "width": 1},
        hoverinfo="skip",
        showlegend=False,
    )
    for m, (name, color) in MODELS.items():
        d = bins[(bins.model == m) & (bins.kind == kind)]
        fig.add_scatter(
            x=100 * d.confidence,
            y=100 * d.accuracy,
            name=name,
            mode="lines+markers",
            line={"color": color, "width": 2},
            marker={"size": 8, "line": {"color": "#ffffff", "width": 2}},
            customdata=100 * d.share,
            hovertemplate=name
            + "<br>Stated %{x:.0f}%, observed %{y:.0f}%<br>%{customdata:.1f}% of points"
            "<extra></extra>",
        )
    fig.update_xaxes(title="Stated confidence (%)", range=[0, 100])
    fig.update_yaxes(title="Observed accuracy (%)", range=[0, 100])
    return html(layout(fig, 380), div_id)


def coverage_chart(cov: pd.DataFrame) -> str:
    series = [
        ("v1", "category", "V1, category score", V1_COLOR, "solid"),
        ("v1", "label", "V1, label score", V1_COLOR, "dash"),
        ("beta", "category", "Beta, category score", BETA_COLOR, "solid"),
        ("beta", "label", "Beta, label score", BETA_COLOR, "dash"),
    ]
    fig = go.Figure()
    for m, score, name, color, dash in series:
        d = cov[(cov.model == m) & (cov.level == "top") & (cov.score == score)].sort_values(
            "coverage"
        )
        fig.add_scatter(
            x=100 * d.coverage,
            y=100 * d.accuracy,
            name=name,
            mode="lines",
            line={"color": color, "width": 2, "dash": dash},
            hovertemplate=name
            + "<br>Keep %{x:.0f}% of points: %{y:.1f}% category accuracy<extra></extra>",
        )
    fig.add_hline(y=90, line={"color": INK_2, "dash": "dot", "width": 1})
    fig.update_xaxes(title="Share of points kept (highest scores first, %)", range=[0, 100])
    fig.update_yaxes(title="Category accuracy of kept points (%)", range=[40, 100])
    return html(layout(fig, 420), "coverage")


def facts(
    summary: pd.DataFrame, ts: pd.DataFrame, ops: pd.DataFrame, cal: pd.DataFrame, sh: pd.DataFrame
) -> dict[str, str]:
    s = summary.set_index(["site", "space"])
    t = ts.set_index("key")["value"]
    cn_top, cn_shared = s.loc[("coralnet", "top")], s.loc[("coralnet", "model_shared")]
    mr_top = s.loc[("mermaid", "top")]
    op = ops[(ops.scenario == "Top-level selective accuracy ≥ 90% (category score)")].set_index(
        "model"
    )
    ece = cal[(cal.site == "coralnet") & (cal.kind == "top")].set_index("model")["ece"]
    v1_hist = sh[sh.model == "v1"]
    training_points = int(t["train_points"] + t["ref_points"] + t["val_points"])
    return {
        "cn_points": f"{int(cn_top.points):,}",
        "cn_sources": f"{int(cn_top.sources)}",
        "cn_top_v1": pct(cn_top.v1_accuracy),
        "cn_top_beta": pct(cn_top.beta_accuracy),
        "cn_top_diff": f"{round(100 * cn_top.v1_accuracy, 1) - round(100 * cn_top.beta_accuracy, 1):.1f}",
        "cn_top_ci": f"{100 * cn_top.diff_lo:.1f} to {100 * cn_top.diff_hi:.1f}",
        "cn_shared_v1": pct(cn_shared.v1_accuracy),
        "cn_shared_beta": pct(cn_shared.beta_accuracy),
        "cn_shared_labels": f"{int(cn_shared.labels)}",
        "cn_cover_v1": f"{100 * cn_top.v1_cover_error:.1f}",
        "cn_cover_beta": f"{100 * cn_top.beta_cover_error:.1f}",
        "cn_wins_v1": f"{int(cn_top.v1_better_sources)}",
        "cn_wins_beta": f"{int(cn_top.beta_better_sources)}",
        "cn_ties": f"{int(cn_top.tied_sources)}",
        "mr_points": f"{int(mr_top.points):,}",
        "mr_wins_v1": f"{int(mr_top.v1_better_sources)}",
        "mr_wins_beta": f"{int(mr_top.beta_better_sources)}",
        "mr_projects": f"{int(mr_top.sources)}",
        "mr_top_v1": pct(mr_top.v1_accuracy),
        "mr_top_beta": pct(mr_top.beta_accuracy),
        "mr_top_ci": f"{100 * mr_top.diff_lo:+.1f} to {100 * mr_top.diff_hi:+.1f}",
        "v1_share_from_080": pct(v1_hist[v1_hist.bin_lo >= 0.795].share.sum(), 0),
        "ece_v1": f"{100 * ece['v1']:.1f}",
        "ece_beta": f"{100 * ece['beta']:.1f}",
        "keep90_v1": pct(op.loc["v1", "coverage"], 0),
        "keep90_beta": pct(op.loc["beta", "coverage"], 0),
        "keep90_beta_at_v1": pct(op.loc["beta_at_v1_coverage", "accuracy"]),
        "coralnet_sources": f"{int(t['coralnet_training_sources']):,}",
        "mermaid_projects": f"{int(t['mermaid_training_projects'])}",
        "mermaid_holdout_projects": f"{int(t['mermaid_holdout_projects'])}",
        "mermaid_points": f"{int(t['mermaid_training_points']):,}",
        "mermaid_share": pct(t["mermaid_training_points"] / training_points),
        "images": f"{int(t['images']):,}",
        "training_points": f"{training_points:,}",
        "train_points": f"{int(t['train_points']):,}",
        "ref_points": f"{int(t['ref_points']):,}",
        "val_points": f"{int(t['val_points']):,}",
        "labels": f"{int(t['labels'])}",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "_site")
    args = ap.parse_args()

    summary = read("summary")
    per_label = read("per_label")
    per_category = read("per_category")
    conf_cat = read("confusion_category")
    conf_label = read("confusion_label")
    hold_src = read("holdout_sources").sort_values("points", ascending=False)
    train_src = read("training_sources").sort_values("training_points", ascending=False)
    ts = read("training_summary")
    # An empty includes cell means no finer label rolls up into this one.
    tl = pd.read_csv(DATA / "training_labels.csv", keep_default_na=False)
    cal_bins = read("calibration_bins")
    cal_sum = read("calibration_summary")
    cov = read("coverage")
    ops = read("operating_points")
    sh = read("score_hist")
    mr_projects = read("holdout_mermaid_projects")

    cn_cat = per_category[per_category.site == "coralnet"]
    mr_cat = per_category[per_category.site == "mermaid"]
    cat_order = cn_cat.sort_values("points", ascending=False).category.tolist()
    cn_labels = per_label[per_label.site == "coralnet"]
    label_order = cn_labels.sort_values(["top_level", "label"]).label.tolist()
    weak = cn_labels.sort_values("v1_f1").head(10)
    test_points = cn_labels.set_index("label").points
    under_500 = tl[tl.training_points < 500].assign(test_points=lambda d: d.label.map(test_points))
    top_of = cn_labels.set_index("label").top_level
    hc = conf_label[
        (conf_label.site == "coralnet") & (conf_label.model == "v1") & (conf_label.true == "Hard coral")
    ]
    hc_top = hc.predicted.map(top_of)
    assert hc_top.notna().all(), "confusion_label predicts a label missing from per_label"
    hc_label = cn_labels.set_index("label").loc["Hard coral"]
    hard_coral = {
        "to_genus": pct(hc[(hc.predicted != "Hard coral") & (hc_top == "Hard coral")].share.sum(), 0),
        "label_f1": pct(hc_label.v1_f1, 0),
        "category_f1": pct(cn_cat.set_index("category").loc["Hard coral", "v1_f1"], 0),
    }

    charts = {
        "category_f1": category_f1_chart(cn_cat, "category-f1"),
        "cover_bias": cover_bias_chart(cn_cat),
        "confusion_category": confusion_chart(
            conf_cat[conf_cat.site == "coralnet"], "confusion-category", 560, cat_order
        ),
        "confusion_label": confusion_chart(conf_label, "confusion-label", 1500, label_order, 1500),
        "label_f1": per_label_chart(cn_labels),
        "source_scatter": source_scatter(hold_src),
        "source_map": source_map(train_src, hold_src),
        "training_labels": training_labels_chart(tl),
        "score_hist": score_hist_chart(sh),
        "reliability_top": reliability_chart(cal_bins, "top", "reliability-top"),
        "reliability_fine": reliability_chart(cal_bins, "fine", "reliability-fine"),
        "coverage": coverage_chart(cov),
    }

    env = Environment(loader=FileSystemLoader(HERE), autoescape=True, undefined=StrictUndefined)
    env.filters["pct"] = pct
    page = env.get_template("template.html.j2").render(
        f=facts(summary, ts, ops, cal_sum, sh),
        charts=charts,
        summary=summary.to_dict("records"),
        cn_cat=cn_cat.sort_values("points", ascending=False).to_dict("records"),
        mr_cat=mr_cat.sort_values("points", ascending=False).to_dict("records"),
        mr_projects=mr_projects.to_dict("records"),
        mr_largest_share=pct(mr_projects.points.max() / mr_projects.points.sum(), 0),
        mr_single_project=mr_cat[mr_cat.groups == 1].category.tolist(),
        labels=cn_labels.sort_values(["top_level", "label"]).to_dict("records"),
        weak=weak.to_dict("records"),
        under_500=under_500.to_dict("records"),
        hard_coral=hard_coral,
        hold_src=hold_src.to_dict("records"),
        train_src=train_src.to_dict("records"),
        unlisted=int((~train_src.in_public_listing.astype(bool)).sum()),
        unmapped=int((~mappable(train_src)).sum()),
        training_labels=tl.to_dict("records"),
        ops=ops.to_dict("records"),
        launch_url=LAUNCH_URL,
        beta_url=BETA_URL,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(page)
    (args.out / "plotly.min.js").write_text(get_plotlyjs())
    print(f"wrote {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
