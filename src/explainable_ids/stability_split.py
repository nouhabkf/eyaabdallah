"""Stabilité des explications selon un second découpage du train.

Le train officiel, du lundi au mercredi, est repartitionné par journée.
Deux apprentissages disjoints de ce bloc sont comparés au classement SHAP
déjà obtenu sur le train complet. Le jeudi sert d'échantillon commun.
Le vendredi n'est pas lu. Le modèle officiel n'est pas réécrit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from explainable_ids.config import resolve_paths
from explainable_ids.friday_eval import FRIDAY_START
from explainable_ids.stability_explain import (
    EXPECTED_TRAIN_ROWS,
    SHAP_ROWS,
    SHAP_SEED,
    _fit_and_explain,
    _heatmap,
    _read_before_friday,
    _sha256_file,
    _write_csv,
    jaccard_top,
    spearman_ranks,
)
from explainable_ids.train import EXPECTED_VALIDATION_ROWS

OFFICIAL_MODEL_NAME = "xgboost.joblib"
# Chaque coupe tient une journée hors de l'apprentissage. Leur réunion avec
# cette journée reconstitue le train officiel, sans chevauchement.
DAY_SPLITS = (
    {
        "run_id": "lundi-mardi",
        "train_days": ("Monday", "Tuesday"),
        "held_out_days": ("Wednesday",),
    },
    {
        "run_id": "mardi-mercredi",
        "train_days": ("Tuesday", "Wednesday"),
        "held_out_days": ("Monday",),
    },
)


def _pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    rank_left = {item["feature"]: item["rank"] for item in left["ranking"]}
    rank_right = {item["feature"]: item["rank"] for item in right["ranking"]}
    return {
        "left": left["run_id"],
        "right": right["run_id"],
        "jaccard_top10": jaccard_top(
            [item["feature"] for item in left["ranking"][:10]],
            [item["feature"] for item in right["ranking"][:10]],
        ),
        "spearman_full_ranking": spearman_ranks(rank_left, rank_right),
    }


def _families(names: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in sorted(set(names.tolist())):
        if name == "BENIGN":
            continue
        counts[str(name)] = int(np.sum(names == name))
    if int(sum(counts.values())) != int(np.sum(labels == 1)):
        raise RuntimeError("Les familles d'attaque ne couvrent pas les lignes positives.")
    return counts


def _boundary_moves(reference: dict[str, Any], other: dict[str, Any]) -> list[str]:
    """Décrit les variables dont le rang change entre deux tops 10."""
    ref = {item["feature"]: item["rank"] for item in reference["ranking"]}
    alt = {item["feature"]: item["rank"] for item in other["ranking"]}
    names = []
    for item in reference["ranking"][:10]:
        names.append(item["feature"])
    for item in other["ranking"][:10]:
        if item["feature"] not in names:
            names.append(item["feature"])
    moves = []
    for name in names:
        left = ref[name]
        right = alt[name]
        if left != right and (left <= 10 or right <= 10):
            moves.append(f"{name} passe du rang {left} au rang {right}")
    return moves


def write_split_report(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Stabilité des explications selon le découpage",
        "",
        "Cette expérience ajoute un second découpage du train officiel. Elle ne relance pas les graines ni les sous-échantillons. Elle ne lit pas le vendredi et ne réécrit pas le modèle officiel.",
        "",
        "## Protocole",
        "",
        "Le découpage officiel apprend sur le lundi, le mardi et le mercredi. Son classement SHAP est celui de la graine 42 déjà enregistré, sur le même échantillon de 2 000 flux du jeudi.",
        "",
        "Le second découpage repartitionne ce même bloc par journée. Chaque ligne du train officiel appartient à une seule journée, donc à un seul côté de la coupe. Deux apprentissages sont ajustés, avec les hyperparamètres officiels et la graine de modèle 42 :",
        "",
        "- lundi et mardi, le mercredi tenu hors de l'apprentissage ;",
        "- mardi et mercredi, le lundi tenu hors de l'apprentissage.",
        "",
        "L'imputation et `scale_pos_weight` sont ajustés sur les lignes de la coupe, pas sur le train complet. Le jeudi n'entre dans aucun apprentissage. Les explications portent sur l'échantillon SHAP déjà tiré, graine 42, avant le groupe de lignes qui contient le vendredi.",
        "",
        "Le Jaccard compare les dix premières variables. Spearman compare les 61 rangs. Aucun seuil de réussite n'est appliqué.",
        "",
        "## Effectifs des coupes",
        "",
        "| Découpage | Journées apprises | Journée tenue hors | Lignes | Attaques |",
        "|---|---|---|---:|---:|",
    ]
    for run in payload["runs"]:
        held = ", ".join(run["held_out_days"]) if run["held_out_days"] else "aucune"
        learned = ", ".join(run["train_days"])
        lines.append(
            f"| {run['run_id']} | {learned} | {held} | {run['train_rows']} | {run['train_attacks']} |"
        )
    lines.extend(
        [
            "",
            "## Dix premières variables",
            "",
            "| Découpage | Ordre |",
            "|---|---|",
        ]
    )
    for run in payload["runs"]:
        names = ", ".join(item["feature"] for item in run["ranking"][:10])
        lines.append(f"| {run['run_id']} | {names} |")
    lines.extend(["", "| Paire | Jaccard du top 10 | Spearman des 61 rangs |", "|---|---:|---:|"])
    for row in payload["pairs"]:
        lines.append(
            f"| {row['left']} / {row['right']} | {row['jaccard_top10']:.3f} | {row['spearman_full_ranking']:.3f} |"
        )
    lines.extend(["", "## Lecture", "", payload["reading"], "", "## Limites", ""])
    lines.extend(f"- {item}" for item in payload["limits"])
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_split_stability(config: dict[str, Any]) -> dict[str, Any]:
    """Compare le SHAP du train complet à deux partitions par journée."""
    paths = resolve_paths(config)
    official_path = paths["models"] / OFFICIAL_MODEL_NAME
    training_path = paths["metrics"] / "training_validation.json"
    threshold_path = paths["metrics"] / "xgboost_threshold.json"
    friday_path = paths["metrics"] / "friday_evaluation.json"
    stability_path = paths["metrics"] / "stability_explanations.json"
    watched = {
        official_path: _sha256_file(official_path),
        training_path: _sha256_file(training_path),
        threshold_path: _sha256_file(threshold_path),
        friday_path: _sha256_file(friday_path),
        stability_path: _sha256_file(stability_path),
    }
    training = json.loads(training_path.read_text(encoding="utf-8"))
    official_params = dict(next(row for row in training["models"] if row["family"] == "xgboost")["search"]["best_params"])
    names = list(training["kept_features"])
    if len(names) != 61:
        raise RuntimeError("Le modèle officiel n'a pas 61 caractéristiques.")
    previous = json.loads(stability_path.read_text(encoding="utf-8"))
    official_ranking = next(row for row in previous["experiment_a"] if row["run_id"] == "graine-42")
    sample_path = paths["metrics"] / "stability_shap_sample_indices.npy"
    shap_index = np.load(sample_path)
    if shap_index.shape != (SHAP_ROWS,):
        raise RuntimeError("L'échantillon SHAP enregistré n'a pas 2 000 flux.")

    loaded, safe_end = _read_before_friday(
        paths["interim"] / "flows.parquet",
        names + ["label", "label_original", "source_day"],
    )
    labels = np.asarray(loaded["label"])
    originals = np.asarray(loaded["label_original"], dtype=object)
    days = np.asarray(loaded["source_day"], dtype=object)
    y_train = labels[:EXPECTED_TRAIN_ROWS].astype(np.int8)
    train_days = days[:EXPECTED_TRAIN_ROWS]
    train_names = originals[:EXPECTED_TRAIN_ROWS]
    if set(train_days.tolist()) != {"Monday", "Tuesday", "Wednesday"}:
        raise RuntimeError("Le train officiel ne contient pas exactement lundi, mardi et mercredi.")
    if int(np.sum(y_train == 1)) != 202_780 or int(np.sum(y_train == 0)) != 1_324_353:
        raise RuntimeError("Le train lu n'a pas les effectifs officiels.")
    validation_end = safe_end - EXPECTED_TRAIN_ROWS
    if int(np.max(shap_index)) >= validation_end:
        raise RuntimeError("L'échantillon SHAP sort de la partie du jeudi lisible sans le vendredi.")
    absolute_rows = EXPECTED_TRAIN_ROWS + shap_index
    if int(np.max(absolute_rows)) >= FRIDAY_START:
        raise RuntimeError("L'échantillon SHAP atteint le vendredi.")
    matrix = np.column_stack([np.asarray(loaded[name], dtype=np.float32) for name in names])
    del loaded
    x_train = np.ascontiguousarray(matrix[:EXPECTED_TRAIN_ROWS])
    raw_sample = np.ascontiguousarray(matrix[EXPECTED_TRAIN_ROWS:][shap_index])
    del matrix

    official_run = {
        "run_id": "officiel-lundi-mercredi",
        "experiment": "chronological_day_split",
        "train_days": ["Monday", "Tuesday", "Wednesday"],
        "held_out_days": [],
        "train_rows": EXPECTED_TRAIN_ROWS,
        "train_attacks": 202_780,
        "families": _families(train_names, y_train),
        "ranking": official_ranking["ranking"],
        "model_seed": 42,
        "refit": False,
    }
    runs = [official_run]
    stability_dir = paths["models"] / "stability"
    stability_dir.mkdir(parents=True, exist_ok=True)
    from joblib import dump

    for spec in DAY_SPLITS:
        mask = np.isin(train_days, list(spec["train_days"]))
        held = np.isin(train_days, list(spec["held_out_days"]))
        if int(np.sum(mask)) + int(np.sum(held)) != EXPECTED_TRAIN_ROWS or int(np.sum(mask & held)) != 0:
            raise RuntimeError("La coupe par journée n'est pas une partition du train officiel.")
        y_fit = y_train[mask]
        fitted = _fit_and_explain(
            config,
            official_params,
            42,
            np.ascontiguousarray(x_train[mask]),
            y_fit,
            raw_sample,
            names,
        )
        destination = stability_dir / f"xgboost_split_{spec['run_id']}.joblib"
        if destination.name == OFFICIAL_MODEL_NAME or destination.resolve() == official_path.resolve():
            raise RuntimeError("Un découpage de stabilité vise le fichier officiel.")
        dump(fitted.pop("pipeline"), destination, compress=1, protocol=4)
        fitted["run_id"] = spec["run_id"]
        fitted["experiment"] = "chronological_day_split"
        fitted["train_days"] = list(spec["train_days"])
        fitted["held_out_days"] = list(spec["held_out_days"])
        fitted["families"] = _families(train_names[mask], y_fit)
        fitted["model_seed"] = 42
        fitted["refit"] = True
        fitted["model_path"] = str(destination)
        runs.append(fitted)
        print(
            f"{spec['run_id']} terminé en {fitted['train_seconds']:.1f} s, "
            f"{fitted['train_rows']} lignes, {fitted['train_attacks']} attaques",
            flush=True,
        )

    for path, digest in watched.items():
        if _sha256_file(path) != digest:
            raise RuntimeError(f"Un fichier officiel a changé : {path.name}.")

    pairs = [_pair(runs[0], runs[1]), _pair(runs[0], runs[2]), _pair(runs[1], runs[2])]
    moves = {
        runs[1]["run_id"]: _boundary_moves(runs[0], runs[1]),
        runs[2]["run_id"]: _boundary_moves(runs[0], runs[2]),
    }
    payload: dict[str, Any] = {
        "official_model_modified": False,
        "friday_read": False,
        "friday_rows_used": 0,
        "threshold_modified": False,
        "hyperparameters_modified": False,
        "hyperparameters": official_params,
        "role": "second découpage chronologique du train officiel, par journée",
        "shap_sample": {
            "rows": SHAP_ROWS,
            "seed": SHAP_SEED,
            "source": "stability_shap_sample_indices.npy",
            "validation_rows_excluded_with_friday_group": int(
                EXPECTED_VALIDATION_ROWS - (safe_end - EXPECTED_TRAIN_ROWS)
            ),
            "max_absolute_row": int(np.max(absolute_rows)),
        },
        "runs": runs,
        "pairs": pairs,
        "moves_against_official": moves,
        "limits": [
            "Le mercredi porte l'essentiel des attaques du train, surtout DoS Hulk. Le retirer change la composition des attaques apprises, pas seulement la taille de l'échantillon.",
            "Le lundi est surtout du trafic normal. Le retirer change le poids du trafic bénin face aux attaques du mardi et du mercredi.",
            "L'échantillon d'explication reste le jeudi, qui contient peu d'attaques et aucune famille du vendredi.",
            "Les hyperparamètres restent ceux choisis sur le train complet. Ils ne sont pas recherchés de nouveau sur chaque coupe.",
            "Cette comparaison n'utilise pas le vendredi et ne remplace pas l'évaluation officielle.",
        ],
    }
    payload["reading"] = _reading(payload)
    result = paths["metrics"] / "stability_split.json"
    temporary = result.with_suffix(".json.partial")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(result)
    top_rows = []
    for run in runs:
        for item in run["ranking"][:10]:
            top_rows.append({"run_id": run["run_id"], "experiment": run["experiment"], **item})
    _write_csv(
        paths["tables"] / "stability_split_top10.csv",
        top_rows,
        ["run_id", "experiment", "rank", "feature", "mean_abs_shap"],
    )
    _write_csv(
        paths["tables"] / "stability_split_agreement.csv",
        pairs,
        ["left", "right", "jaccard_top10", "spearman_full_ranking"],
    )
    _heatmap(runs, paths["figures"] / "stability_split_ranks.png")
    write_split_report(payload, paths["project_root"] / "docs" / "stability_split.md")
    return payload


def _reading(payload: dict[str, Any]) -> str:
    by_id = {row["left"] + "/" + row["right"]: row for row in payload["pairs"]}
    first = by_id["officiel-lundi-mercredi/lundi-mardi"]
    second = by_id["officiel-lundi-mercredi/mardi-mercredi"]
    between = by_id["lundi-mardi/mardi-mercredi"]
    move_a = "; ".join(payload["moves_against_official"]["lundi-mardi"]) or "aucun déplacement dans le top 10"
    move_b = "; ".join(payload["moves_against_official"]["mardi-mercredi"]) or "aucun déplacement dans le top 10"
    return (
        "Le classement officiel, appris du lundi au mercredi, sert de référence. "
        f"Retirer le mercredi donne un Jaccard de {first['jaccard_top10']:.3f} et un Spearman de {first['spearman_full_ranking']:.3f}. "
        f"Déplacements : {move_a}. "
        f"Retirer le lundi donne un Jaccard de {second['jaccard_top10']:.3f} et un Spearman de {second['spearman_full_ranking']:.3f}. "
        f"Déplacements : {move_b}. "
        f"Les deux coupes entre elles ont un Jaccard de {between['jaccard_top10']:.3f} et un Spearman de {between['spearman_full_ranking']:.3f}. "
        "Le mercredi concentre les dénis de service du train. Son retrait change les attaques vues par le modèle, et le classement SHAP bouge davantage que lorsque seul le lundi, surtout bénin, est tenu hors de l'apprentissage."
    )
