"""Copy the shared demo GIF and metrics into both prototypes, so neither holds its own copy."""
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parent
cm = root.parent / "ML projects" / "creator-momentum"
meta = json.loads((cm / "models" / "current" / "metadata.json").read_text())

data = {
    "version": meta["version"],
    "horizons": [
        {"horizon": name, "model": round(h["mae_model"], 4), "baseline": round(h["mae_baseline"], 4)}
        for name, h in meta["metrics"]["horizons"]["by_horizon"].items()
    ],
}

for data_dir, media_dir in [("astro/src/data", "astro/public"), ("quarto", "quarto")]:
    (root / data_dir).mkdir(parents=True, exist_ok=True)
    (root / data_dir / "metrics.json").write_text(json.dumps(data, indent=2))
    (root / media_dir).mkdir(parents=True, exist_ok=True)
    shutil.copy(cm / "docs" / "media" / "demo.gif", root / media_dir / "demo.gif")
