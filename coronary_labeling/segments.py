"""SCCT 18-segment coronary model: names, groups and display colors."""

SEGMENT_NAMES = {
    1: "pRCA", 2: "mRCA", 3: "dRCA", 4: "R-PDA", 5: "LM", 6: "pLAD",
    7: "mLAD", 8: "dLAD", 9: "D1", 10: "D2", 11: "pLCx", 12: "OM1",
    13: "LCx", 14: "OM2", 15: "L-PDA", 16: "R-PLB", 17: "RI", 18: "L-PLB",
    19: "tertiary",
}

# Segments used for training and evaluation. 15 and 18 only exist in
# left-dominant anatomies, which do not occur in the ASOCA training set.
ARTERY_SEGMENTS = {
    "rca": [1, 2, 3, 4, 16],
    "lca": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17],
}

SEGMENT_COLORS = {
    1: "#006400", 2: "#FFFF00", 3: "#8B4513", 4: "#0000FF", 5: "#FF0000",
    6: "#FFA500", 7: "#6B8E23", 8: "#A52A2A", 9: "#7CFC00", 10: "#2F1B0C",
    11: "#F5F5DC", 12: "#DFFF00", 13: "#C8A2C8", 14: "#FFFFE0",
    15: "#DAA520", 16: "#CCFF00", 17: "#00008B", 18: "#B22222",
    19: "#FF4500",
}


def segment_title(segment_id):
    """Return a display name such as ``"6 - pLAD"``."""
    return f"{segment_id} - {SEGMENT_NAMES.get(segment_id, 'unlabeled')}"
