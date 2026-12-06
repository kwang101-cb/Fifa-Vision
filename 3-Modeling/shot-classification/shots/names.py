"""Model names, roles and colours used in every table and figure.

Naming (kept consistent across notebooks):
  * champion / challenger  = the two video-only (pixels) models: LSTM vs mean-pool + logistic regression
  * hybrid                 = video features + StatsBomb shot geometry (NOT pixels-only)
  * reference              = baselines that are not vision models (geometry-only, xG, majority class)
"""
LSTM = "Video LSTM (champion)"
MEANPOOL = "Video mean-pool + LogReg (challenger)"
SHUFFLED = "Ablation: LSTM, shuffled frames"
GEO_BASE = "Geometry LogReg (dist + angle only)"
XG = "StatsBomb xG"
MAJORITY = "Majority class"

HYBRID = "Hybrid LogReg (video + geometry)"
HYBRID_MLP = "Hybrid MLP variant (video + geometry)"
GEO_FULL = "Geometry-only LogReg (full context)"

PART1_MODELS = [LSTM, MEANPOOL, SHUFFLED, GEO_BASE, XG, MAJORITY]
HYBRID_MODELS = [HYBRID, HYBRID_MLP, GEO_FULL]

VIDEO, HYB, REF = "vision (video only)", "hybrid (video + geometry)", "reference (not vision)"
ROLE = {LSTM: VIDEO, MEANPOOL: VIDEO, HYBRID: HYB, HYBRID_MLP: HYB,
        GEO_FULL: REF, GEO_BASE: REF, XG: REF, MAJORITY: REF}
ROLE_COLOR = {VIDEO: "#3F6C9B", HYB: "#C8553D", REF: "#9AA0A8"}

COLOR = {LSTM: "#C8553D", MEANPOOL: "#3F6C9B", XG: "#333333", GEO_BASE: "#5B9A8B",
         SHUFFLED: "#D9A441", MAJORITY: "#AAAAAA"}

# Column names used in the archived Colab experiment's oof_frozen.csv (kept so that file can be regenerated)
LEGACY = {LSTM: "Video-only LSTM (Part 1)", MEANPOOL: "Challenger: video-only mean-pool + LogReg",
          XG: "StatsBomb xG", GEO_BASE: "Geometry LogReg (dist + angle only)", MAJORITY: "Majority class",
          HYBRID: "Champion: multimodal LogReg (video + geometry)",
          HYBRID_MLP: "Multimodal MLP variant (video + geometry)", GEO_FULL: "Geometry-only LogReg (full context)",
          SHUFFLED: "Ablation: LSTM, shuffled frames"}
