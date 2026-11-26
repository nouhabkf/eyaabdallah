"""Second découpage du train et comparaison SHAP. Vendredi non lu."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from explainable_ids.config import load_config
from explainable_ids.stability_split import run_split_stability


def main() -> int:
    result = run_split_stability(load_config())
    pair = result["pairs"][0]
    print(
        "Découpage terminé. "
        f"Jaccard officiel / lundi-mardi {pair['jaccard_top10']:.3f}. "
        "Modèle officiel inchangé. Vendredi non lu."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
