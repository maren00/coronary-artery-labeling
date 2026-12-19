"""3D plots of labeled centerlines."""

import matplotlib.pyplot as plt
import plotly.graph_objects as go

from .segments import SEGMENT_COLORS, segment_title


def plot_segments_interactive(df, column="Branch ID", title="Coronary segments", size=4):
    """Interactive Plotly scatter, one trace per segment."""
    figure = go.Figure()
    for segment, points in df.groupby(column):
        figure.add_trace(go.Scatter3d(
            x=points["Px"], y=points["Py"], z=points["Pz"], mode="markers",
            marker=dict(size=size, color=SEGMENT_COLORS.get(segment, "grey")),
            name=segment_title(segment),
        ))
    figure.update_layout(title=title, height=800, scene=dict(
        xaxis_title="Px (mm)", yaxis_title="Py (mm)", zaxis_title="Pz (mm)",
        aspectmode="data",
    ))
    return figure


def plot_segments(tables, column="Branch ID", titles=None):
    """Static Matplotlib version with one panel per table."""
    figure = plt.figure(figsize=(6 * len(tables), 5.5))
    for i, df in enumerate(tables):
        axes = figure.add_subplot(1, len(tables), i + 1, projection="3d")
        for segment, points in df.groupby(column):
            axes.scatter(
                points["Px"], points["Py"], points["Pz"], s=10, depthshade=False,
                color=SEGMENT_COLORS.get(segment, "grey"),
                edgecolors="0.4", linewidths=0.2, label=segment_title(segment),
            )
        axes.set(xlabel="Px (mm)", ylabel="Py (mm)", zlabel="Pz (mm)")
        axes.set_title(titles[i] if titles else "")
        axes.set_aspect("equal")
        axes.legend(fontsize=8, loc="upper left", markerscale=2)
    figure.tight_layout()
    return figure
