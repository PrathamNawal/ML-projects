"""Copy the demo GIF and current model metrics out of the Creator Momentum project."""
import json
import shutil
from pathlib import Path

site = Path(__file__).resolve().parents[1]
cm = site.parent / "ML projects" / "creator-momentum"
meta = json.loads((cm / "models" / "current" / "metadata.json").read_text())
labels = {"<=24h": "Looking up to 1 day ahead", "24-72h": "1 to 3 days ahead", ">72h": "More than 3 days ahead"}

data = {
    "version": meta["version"],
    "horizons": [
        {"horizon": labels.get(name, name), "model": h["mae_model"], "baseline": h["mae_baseline"]}
        for name, h in meta["metrics"]["horizons"]["by_horizon"].items()
    ],
}

(site / "src" / "data").mkdir(parents=True, exist_ok=True)
(site / "src" / "data" / "metrics.json").write_text(json.dumps(data, indent=2))
(site / "public").mkdir(exist_ok=True)
shutil.copy(cm / "docs" / "media" / "demo.gif", site / "public" / "demo.gif")
