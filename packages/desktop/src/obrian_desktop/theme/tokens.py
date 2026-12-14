"""Design tokens — single source of truth for the OBrian Desktop visual system."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Palette:
    bg: str
    sidebar_bg: str
    surface: str
    surface_alt: str
    hover: str
    text: str
    text_secondary: str
    text_muted: str
    border: str
    line: str
    accent: str
    accent_hover: str
    accent_pressed: str
    on_accent: str
    success: str
    warning: str
    error: str
    selection: str


DARK = Palette(
    bg="#161616",
    sidebar_bg="#1B1B1B",
    surface="#212121",
    surface_alt="#2A2A2A",
    hover="#333333",
    text="#F5F5F5",
    text_secondary="#A3A3A3",
    text_muted="#6E6E6E",
    border="#333333",
    line="#2A2A2A",
    accent="#F5F5F5",
    accent_hover="#FFFFFF",
    accent_pressed="#D4D4D4",
    on_accent="#161616",
    success="#5BB98A",
    warning="#D9A85E",
    error="#E5484D",
    selection="#333333",
)

LIGHT = Palette(
    bg="#FFFFFF",
    sidebar_bg="#FAFAFA",
    surface="#FFFFFF",
    surface_alt="#F5F5F5",
    hover="#EAEAEA",
    text="#171717",
    text_secondary="#525252",
    text_muted="#8A8A8A",
    border="#E0E0E0",
    line="#EBEBEB",
    accent="#171717",
    accent_hover="#000000",
    accent_pressed="#404040",
    on_accent="#FAFAFA",
    success="#1E7F4F",
    warning="#9A6B1F",
    error="#D64545",
    selection="#E5E5E5",
)

# Spacing scale (px) — use these, not arbitrary values.
SPACE_XS = 4
SPACE_SM = 8
SPACE_MD = 12
SPACE_LG = 16
SPACE_XL = 20
SPACE_XXL = 24
SPACE_XXXL = 32

CONTROL_HEIGHT = 30
BUTTON_HEIGHT = 30
INPUT_HEIGHT = 32
SIDEBAR_WIDTH = 232
PAGE_MARGIN = 28
ROW_HEIGHT = 34
ICON_SIZE = 16
