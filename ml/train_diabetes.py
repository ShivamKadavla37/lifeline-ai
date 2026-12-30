"""Wrapper around the unified Phase 2 pipeline for Diabetes."""

from ml.train_all import train_disease, write_metrics_and_model_card

if __name__ == "__main__":
    import json
    from ml.train_all import MODELS_DIR

    all_meta = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8")) if (MODELS_DIR / "metrics.json").exists() else {}
    all_meta["diabetes"] = train_disease("diabetes")
    write_metrics_and_model_card(all_meta)
