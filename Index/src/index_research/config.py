"""Final strategy components; extracted from the frozen research implementation."""

MEAN, PASSIVE = "hgb_mean_fast20", "passive_weekly"

SOURCES = ("hgb_cardinal", "hgb_blend_cubic")

AUX = {s + "_unscaled": s for s in SOURCES}
