"""Couleurs porteuses de sens : une couleur par écurie, deux nuances pour les coéquipiers."""
from __future__ import annotations

COMPOUND_COLORS = {
    "SOFT": "#FF3333",
    "MEDIUM": "#FFD12E",
    "HARD": "#F0F0EC",
    "INTERMEDIATE": "#43B02A",
    "WET": "#0067FF",
    "UNKNOWN": "#888888",
    "TEST_UNKNOWN": "#888888",
}

COMPOUND_LABELS = {
    "SOFT": "Tendre", "MEDIUM": "Medium", "HARD": "Dur",
    "INTERMEDIATE": "Intermédiaire", "WET": "Pluie", "UNKNOWN": "Inconnu",
}


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (136, 136, 136)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _hex(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{max(0, min(255, round(c))):02x}" for c in rgb)


def luminance(hex_color: str) -> float:
    r, g, b = (c / 255 for c in _rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def teammate_shade(hex_color: str) -> str:
    """Seconde nuance d'une couleur d'écurie : plus claire, ou plus sombre si déjà claire."""
    rgb = _rgb(hex_color)
    if luminance(hex_color) > 0.65:
        target, amount = (0, 0, 0), 0.38
    else:
        target, amount = (255, 255, 255), 0.45
    return _hex(tuple(c + (t - c) * amount for c, t in zip(rgb, target)))


def assign_driver_colors(meta: dict) -> None:
    for d in meta.get("drivers", []):
        base = d.get("team_color") or "#888888"
        if luminance(base) < 0.08:  # couleur trop sombre sur fond noir
            base = teammate_shade(base)
        d["color"] = base if d.get("teammate_index", 0) == 0 else teammate_shade(base)
        d["dash"] = "solid" if d.get("teammate_index", 0) == 0 else "dash"


def compound_color(compound: str | None) -> str:
    return COMPOUND_COLORS.get(str(compound).upper(), "#888888")


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = _rgb(hex_color)
    return f"rgba({r},{g},{b},{alpha})"
