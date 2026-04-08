"""
Normalized (0–1) waypoint definitions for all tracks.

Each entry: {"width": int (pixels at TRACK_SCALE=4), "points": [(x, y), ...]}
Width is the half-width in scaled pixels used when building boundary polygons.
Coordinates are normalized 0–1; build_track() scales them to world pixels.
"""

TRACK_LAYOUTS: dict = {
    # ── Monaco Grand Prix Circuit ──────────────────────────────────────────
    # Original JS-based waypoints
    "Monaco": {
        "width": 38,
        "points": [
            (0.15, 0.12), (0.22, 0.10), (0.30, 0.08), (0.38, 0.07),
            (0.42, 0.08), (0.44, 0.12),
            (0.47, 0.18), (0.50, 0.24),
            (0.54, 0.28), (0.58, 0.28), (0.62, 0.26),
            (0.68, 0.22), (0.74, 0.18), (0.80, 0.14),
            (0.85, 0.13), (0.88, 0.16), (0.88, 0.21), (0.85, 0.24),
            (0.87, 0.30), (0.90, 0.36), (0.92, 0.42), (0.90, 0.48),
            (0.85, 0.50), (0.78, 0.52), (0.70, 0.53),
            (0.60, 0.54), (0.50, 0.55),
            (0.44, 0.55), (0.40, 0.54),
            (0.36, 0.53), (0.32, 0.52), (0.28, 0.52),
            (0.24, 0.54), (0.22, 0.58), (0.22, 0.64), (0.22, 0.70),
            (0.22, 0.76), (0.20, 0.80), (0.16, 0.82), (0.12, 0.80),
            (0.10, 0.76), (0.08, 0.70), (0.07, 0.64),
            (0.06, 0.56), (0.06, 0.46), (0.06, 0.36),
            (0.06, 0.26), (0.08, 0.18),
            (0.11, 0.14),
        ],
    },

    # ── Suzuka Circuit ────────────────────────────────────────────────────
    # Original JS-based waypoints
    "Suzuka": {
        "width": 38,
        "points": [
            # Start/Finish straight (bottom)
            (0.50, 0.82), (0.58, 0.80), (0.66, 0.78),
            # Turn 1-2 (right-hander into esses)
            (0.72, 0.74), (0.74, 0.68), (0.72, 0.62),
            # S-Curves (signature esses)
            (0.68, 0.56), (0.72, 0.50), (0.68, 0.44),
            (0.72, 0.38), (0.68, 0.32),
            # Dunlop curve
            (0.64, 0.28), (0.58, 0.26), (0.52, 0.28),
            # Degner curves
            (0.48, 0.32), (0.44, 0.38), (0.40, 0.44),
            # Hairpin
            (0.36, 0.48), (0.32, 0.50), (0.30, 0.48),
            (0.30, 0.44),
            # Spoon curve
            (0.32, 0.38), (0.36, 0.34), (0.40, 0.30),
            # Back straight (heading left under the crossover)
            (0.38, 0.26), (0.34, 0.24), (0.28, 0.24),
            # 130R (fast sweeping left)
            (0.22, 0.26), (0.18, 0.30), (0.16, 0.36),
            # Casio Triangle chicane
            (0.16, 0.42), (0.18, 0.48), (0.22, 0.52),
            # Heading back via underpass area
            (0.26, 0.58), (0.28, 0.64), (0.30, 0.70),
            # Final turns back to straight
            (0.34, 0.76), (0.40, 0.80), (0.46, 0.82),
        ],
    },
}
