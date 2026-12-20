"""Pipeline execution runner and optional debug HUD visualization.

Import ``src.pipeline.runner`` explicitly when invoking programmatically to
avoid ``runpy`` warnings when running ``python -m src.pipeline.runner``.
"""

from src.pipeline.hud import compose_multi_view, draw_frame_hud, draw_polar_radar

__all__ = [
    "compose_multi_view",
    "draw_frame_hud",
    "draw_polar_radar",
]
