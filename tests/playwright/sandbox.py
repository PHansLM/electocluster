"""Preparación y contrastes de artefactos. Solo escribe bajo EC_PW_RUN_DIR."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(app, seed):
    source = Path(os.environ["EC_PW_SOURCE"]).resolve()
    app.mkdir(parents=True, exist_ok=False)
    for folder in ("src", ".streamlit"):
        shutil.copytree(source / folder, app / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Impide que Git descubra el repositorio padre como identidad de esta copia.
    (app / ".git").write_text("gitdir: ./git-not-available\n", encoding="utf-8")
    for directory in ("data/raw", "data/processed", "data/uploads", "results"):
        (app / directory).mkdir(parents=True, exist_ok=True)
    raw = app / "data/raw/lapop_bolivia_2023.dta"
    shutil.copy2(os.environ["EC_PW_DATASET"], raw)
    source_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source,
                                   capture_output=True, text=True, check=False).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=source,
                            capture_output=True, text=True, check=False).stdout
    manifest = {
        "source": str(source), "source_commit": source_commit, "source_status": status,
        "raw_sha256": digest(raw), "seed": seed,
        "copied_files_sha256": {p.relative_to(app).as_posix(): digest(p)
                         for p in (app / "src").rglob("*") if p.is_file()},
        "provenance_note": "La copia no representa un checkout Git limpio. Ver hashes y estado de origen.",
        "weight_policy": "Valores por defecto de constants.py, restablecidos solo en la copia.",
    }
    write(app.parent / "manifest.json", manifest)
    os.chdir(app)
    sys.path.insert(0, str(app))
    from src.weighting.weight_manager import WeightManager
    WeightManager().reset_weights_values()
    manifest["prepared_weights_sha256"] = digest(app / "src/weighting/schemas/feature_weights.json")
    write(app.parent / "manifest.json", manifest)
    import pandas as pd
    frame = pd.read_stata(raw, convert_categoricals=False)
    if frame.shape != (1706, 208):
        raise ValueError(f"Estos casos requieren LAPOP Bolivia 2023 (1706 x 208), recibido {frame.shape}")
    dropped = ["q10inc", "etid", "ocupoit", "q12cn"]
    frame.drop(columns=dropped).to_csv(app.parent / "missing_columns.csv", index=False)
    if seed != "none":
        from src.preprocessing.preprocessor_configured import run_pipeline_configured
        run_pipeline_configured(str(raw), save_report_path=str(app / "results/preprocessing/reporte_real.json"))
    if seed == "run":
        from src.evaluation.execution import run_clustering_experiment
        result = run_clustering_experiment("WKMedoids")
        write(app.parent / "seed_run.json", {"run_id": result.run_id})


def verify(app, mode, download=None):
    import numpy as np
    import pandas as pd
    processed = app / "data/processed/lapop_bolivia_2023_processed.csv"
    frame = pd.read_csv(processed)
    assert frame.shape == (1706, 28), frame.shape
    assert int(frame.isna().sum().sum()) == 0
    assert np.isfinite(frame.to_numpy()).all()
    assert frame.min().min() >= -1e-9 and frame.max().max() <= 1 + 1e-9
    record = {"shape": list(frame.shape), "missing": 0, "dataset_sha256": digest(processed)}
    if mode == "pipeline":
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in (app / "results/metrics").glob("*.json")]
        assert len(runs) == 3, len(runs)
        expected = {"WKMedoids": (13, 0), "W-Hierarchical Clustering": (2, 0), "W-DBSCAN": (4, 1410)}
        assert {r["algorithm"] for r in runs} == set(expected)
        for run in runs:
            assert (run["n_clusters"], run["n_noise"]) == expected[run["algorithm"]]
            assert run["n_samples"] == len(frame)
            assert run["metadata"]["provenance"]["dataset"]["sha256"] == digest(processed)
            assert all(np.isfinite(run["metrics"][k]) for k in ("silhouette", "davies_bouldin", "calinski_harabasz"))
            assignments = pd.read_csv(app / f"results/assignments/{run['run_id']}.csv")
            assert len(assignments) == len(frame)
            assert assignments["index"].tolist() == list(range(len(frame)))
            assert int((assignments.cluster == -1).sum()) == run["n_noise"]
            assert assignments.loc[assignments.cluster != -1, "cluster"].nunique() == run["n_clusters"]
        record["runs"] = runs
    elif mode == "export":
        run_id = json.loads((app.parent / "seed_run.json").read_text(encoding="utf-8"))["run_id"]
        labels = pd.read_csv(app / f"results/assignments/{run_id}.csv").cluster
        exported = pd.read_csv(download)
        assert exported.shape == (13, 31), exported.shape
        assert set(exported.columns) == {"cluster", "size", "percentage", *frame.columns}
        assert exported.cluster.is_unique
        assert set(exported.cluster) == set(labels[labels != -1])
        assert exported["size"].sum() == len(frame)
        for row in exported.itertuples(index=False):
            mask = labels == row.cluster
            assert row.size == int(mask.sum())
            assert abs(row.percentage - round(100 * mask.mean(), 2)) < 1e-9
            for column in frame.columns:
                assert abs(getattr(row, column) - round(frame.loc[mask, column].mean(), 4)) < 1e-9, column
        record["export"] = {"rows": len(exported), "columns": len(exported.columns), "sha256": digest(download)}
    write(app.parent / f"verified_{mode}.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "pipeline", "export"])
    parser.add_argument("app", type=Path)
    parser.add_argument("--seed", choices=["none", "processed", "run"], default="none")
    parser.add_argument("--download", type=Path)
    args = parser.parse_args()
    root = Path(os.environ["EC_PW_RUN_DIR"]).resolve()
    app = args.app.resolve()
    if not app.is_relative_to(root) or app == root:
        parser.error("La copia debe estar dentro del directorio de salida de esta ejecución")
    if args.action == "prepare":
        prepare(app, args.seed)
    else:
        verify(app, args.action, args.download)
