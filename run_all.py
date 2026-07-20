"""One-command reproducible build of the whole pipeline.

Runs each phase as a separate `python -m src.<module>` subprocess. This is
deliberate: `-m` runs each phase with a clean, package-relative import path
(cwd on sys.path), which is more robust across environments than script-by-path
startup. Each phase is isolated, so one failure stops the build with a clear
message, and this launcher itself imports only the standard library.

Run:  python run_all.py
"""
from __future__ import annotations
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("Phase 1 · generate dataset", "src.generate_dataset"),
    ("Phase 1 · data prep",        "src.data_prep"),
    ("Phase 2 · EDA figures",      "src.eda"),
    ("Phase 3+4 · train models",   "src.train_model"),
    ("Phase 6 · build RAG index",  "src.context.rag"),
    ("Phase 7 · run harness",      "src.harness.run_harness"),
]


def main() -> None:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    for title, module in STEPS:
        print(f"\n{'='*70}\n{title}  [python -m {module}]\n{'='*70}", flush=True)
        # -X utf8 keeps em-dashes etc. safe when output is captured/redirected.
        rc = subprocess.run([sys.executable, "-X", "utf8", "-m", module],
                            cwd=HERE, env=env).returncode
        if rc != 0:
            print(f"!! {title} exited with code {rc}", flush=True)
            sys.exit(rc)
    print("\n" + "=" * 70)
    print("All phases complete. Launch the app:  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
