"""Plotly figure 생성과 화면 범위 제어에 필요한 UI helper facade."""

from ui.tool import (
    FIGURE_HEIGHT,
    MAX_PLOT_POINTS,
    build_figure,
    clamp_time_range,
    data_time_bounds,
    freeze_shape_editing,
    ranked_hover_html,
    ranked_metric_pairs,
)

__all__ = [
    "FIGURE_HEIGHT",
    "MAX_PLOT_POINTS",
    "build_figure",
    "clamp_time_range",
    "data_time_bounds",
    "freeze_shape_editing",
    "ranked_hover_html",
    "ranked_metric_pairs",
]
