"""IELTS ↔ CEFR Mapping Module"""

CEFR_TO_BAND = {
    "A1": 1.5,
    "A2": 3.0,
    "B1": 4.5,
    "B2": 6.0,
    "C1": 7.5,
    "C2": 8.5,
}

BAND_TO_CEFR = [
    (1.0, 2.0, "A1"),
    (3.0, 3.5, "A2"),
    (4.0, 5.0, "B1"),
    (5.5, 6.5, "B2"),
    (7.0, 8.0, "C1"),
    (8.5, 9.0, "C2"),
]


def band_to_cefr(band: float) -> str:
    """Convert IELTS band score to CEFR level"""
    for low, high, cefr in BAND_TO_CEFR:
        if low <= band <= high:
            return cefr
    if band < 1.0:
        return "A1"
    return "C2"


def cefr_to_band(cefr: str) -> float:
    """Convert CEFR level to IELTS band equivalent"""
    return CEFR_TO_BAND.get(cefr.upper(), 5.0)


def normalize_target(target_band: float = None, target_cefr: str = None) -> float:
    """Normalize target to unified numeric scale (0-9)"""
    if target_band is not None:
        return float(target_band)
    if target_cefr is not None:
        return cefr_to_band(target_cefr)
    return 6.0  # Default target


def get_gap_description(current_band: float, target_band: float, target_cefr: str = None) -> str:
    """Generate Vietnamese description of the gap between current and target"""
    current_cefr = band_to_cefr(current_band)
    target_cefr_str = target_cefr or band_to_cefr(target_band)
    gap = round(target_band - current_band, 1)
    
    if gap <= 0:
        return f"Bạn đã đạt mục tiêu! Band hiện tại: {current_band} ({current_cefr}), Target: {target_band} ({target_cefr_str})."
    
    return f"Bạn đang ở {current_cefr} (band {current_band}), cần đạt {target_cefr_str} (band {target_band}). Khoảng cách: {gap} band."
