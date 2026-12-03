"""Lanzador de PW01-PW05. No usa ni modifica el servidor local del usuario."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests" / "playwright"


def fingerprint():
    """Protege código, configuración y artefactos locales del prototipo."""
    result = {}
    for directory in ("src", ".streamlit", "data", "results"):
        for file in (ROOT / directory).rglob("*"):
            if file.is_file() and "__pycache__" not in file.parts:
                result[file.relative_to(ROOT).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/raw/lapop_bolivia_2023.dta")
    parser.add_argument("--case", choices=["PW01", "PW02", "PW03", "PW04", "PW05"])
    parser.add_argument("--headed", action="store_true", help="Mostrar el navegador durante la ejecución")
    parser.add_argument("--check", action="store_true", help="Revisar requisitos sin ejecutar casos")
    parser.add_argument("--list", action="store_true", help="Listar casos sin abrir navegador ni preparar datasets")
    parser.add_argument("--timeout-seconds", type=int, default=900, help="Límite por caso, incluye preparación")
    args = parser.parse_args()
    if args.timeout_seconds < 60:
        parser.error("--timeout-seconds debe ser al menos 60")
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    errors = []
    if not npm:
        errors.append("Falta Node.js/npm.")
    for module in ("streamlit", "pandas", "numpy", "sklearn", "sklearn_extra"):
        if importlib.util.find_spec(module) is None:
            errors.append(f"Falta {module} en {sys.executable}. Activa el entorno del proyecto.")
    if not (TESTS / "node_modules/@playwright/test/package.json").is_file():
        errors.append("Instala las dependencias: npm --prefix tests/playwright ci")
    dataset = args.dataset.expanduser().resolve()
    if not args.list and not dataset.is_file():
        errors.append(f"No existe LAPOP local: {dataset}. Usa --dataset RUTA.")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 2
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", EC_PW_PYTHON=sys.executable,
               EC_PW_SOURCE=str(ROOT), EC_PW_DATASET=str(dataset),
               EC_PW_TIMEOUT_MS=str(args.timeout_seconds * 1000),
               EC_PW_HEADED="1" if args.headed else "0")
    if args.check:
        probe = subprocess.run([shutil.which("node"), "-e",
            "const {chromium}=require('@playwright/test');const fs=require('fs');"
            "const p=chromium.executablePath();console.log(p);process.exit(fs.existsSync(p)?0:2)"],
            cwd=TESTS, env=env, check=False)
        if probe.returncode:
            print("Instala Chromium: npm --prefix tests/playwright exec -- playwright install chromium")
            return 2
        print(f"Requisitos disponibles. Python: {sys.executable}\nDataset local: {dataset}")
        print("No se ejecutaron pruebas ni se abrió el navegador.")
        return 0
    run_dir = ROOT / "output/playwright" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True)
    env["EC_PW_RUN_DIR"] = str(run_dir)
    command = [npm, "exec", "--", "playwright", "test", "--config", str(TESTS / "playwright.config.cjs")]
    if args.list:
        command.append("--list")
    if args.case:
        command.extend(["--grep", args.case])
    before = fingerprint()
    (run_dir / "source_before.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
    print(f"Salida: {run_dir}", flush=True)
    code = 1
    try:
        code = subprocess.call(command, cwd=TESTS, env=env)
    except KeyboardInterrupt:
        print("Ejecución interrumpida. Se conservan los artefactos disponibles.", file=sys.stderr)
    finally:
        after = fingerprint()
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        (run_dir / "source_integrity.json").write_text(json.dumps({
            "unchanged": not changed, "changed_paths": changed,
            "scope": "src, .streamlit, data y results. Excluye __pycache__.",
        }, indent=2), encoding="utf-8")
        if changed:
            print("Cambió el proyecto original durante la ejecución. Revisa source_integrity.json.", file=sys.stderr)
            code = 1
    print(f"Código de salida: {code}. Informe y evidencia: {run_dir}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
