"""
main.py  -  Command-line entry point.

Usage
-----
  python main.py inspect_stress          Phase 1  - inspect Kaggle dataset
  python main.py eda                     Phase 3  - EDA (stress only until survey)
  python main.py eda --target burnout    Phase 3  - EDA for burnout survey
  python main.py train                   Phase 5  - train both models
  python main.py train --target stress   Phase 5  - train stress model only
  python main.py train --target burnout  Phase 5  - train burnout model only
  python main.py evaluate                Phase 6  - evaluate both models
  python main.py explain                 Phase 8  - SHAP explanations
  python main.py test                    Phase 12 - run pytest suite
"""

import sys
import argparse
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Command handlers
# ─────────────────────────────────────────────────────────────────────────────

def cmd_inspect_stress(args):
    from src.inspect_stress import inspect
    from src.data_loader import load_stress
    df = load_stress()
    inspect(df)


def cmd_eda(args):
    from src.data_loader import load_stress, load_burnout
    from src.eda import run_stress_eda, run_burnout_eda
    from src.config import BURNOUT_CSV, ensure_directories

    ensure_directories()

    target = getattr(args, "target", "stress")

    if target in ("stress", "both"):
        df = load_stress()
        run_stress_eda(df)

    if target in ("burnout", "both"):
        if not BURNOUT_CSV.exists():
            print(
                "\n[main] Burnout survey CSV not found.\n"
                f"  Expected: {BURNOUT_CSV}\n"
                "  Collect survey responses and place the cleaned CSV there first."
            )
        else:
            from src.preprocessing import prepare_burnout_data
            df_b = load_burnout()
            # Derive label before EDA so target column exists
            from src.preprocessing import derive_burnout_label
            from src.config import BURNOUT_TARGET
            if BURNOUT_TARGET not in df_b.columns:
                df_b[BURNOUT_TARGET] = derive_burnout_label(df_b)
            run_burnout_eda(df_b)


def cmd_train(args):
    from src.data_loader import load_stress, load_burnout
    from src.preprocessing import prepare_stress_data, prepare_burnout_data
    from src.train import run_stress_training, run_burnout_training
    from src.evaluate import evaluate_all_models, plot_model_comparison
    from src.config import BURNOUT_CSV, ensure_directories

    ensure_directories()

    target = getattr(args, "target", "both")

    if target in ("stress", "both"):
        print("\n" + "="*55)
        print("  STRESS MODEL  (Kaggle dataset)")
        print("="*55)
        df = load_stress()
        X_tr, X_te, y_tr, y_te = prepare_stress_data(df)
        pipeline, results, feat_names = run_stress_training(X_tr, X_te, y_tr, y_te)
        report = evaluate_all_models(results, X_te, y_te, "stress")
        plot_model_comparison(report, "stress")

    if target in ("burnout", "both"):
        print("\n" + "="*55)
        print("  BURNOUT MODEL  (Survey data)")
        print("="*55)
        if not BURNOUT_CSV.exists():
            print(
                "\n[main] Burnout CSV not found -- skipping burnout training.\n"
                f"  Place survey CSV at: {BURNOUT_CSV}"
            )
        else:
            df_b = load_burnout()
            X_tr, X_te, y_tr, y_te = prepare_burnout_data(df_b)
            pipeline, results, feat_names = run_burnout_training(X_tr, X_te, y_tr, y_te)
            report = evaluate_all_models(results, X_te, y_te, "burnout")
            plot_model_comparison(report, "burnout")


def cmd_evaluate(args):
    """Re-evaluate saved models on test set (requires CSV and model files)."""
    print("[main] 'evaluate' re-runs evaluation from saved models.")
    print("       For now, run 'python main.py train' which evaluates automatically.")
    print("       Standalone re-evaluation against a new test set: TBD (Phase 6 extension).")


def cmd_explain(args):
    from src.data_loader import load_stress
    from src.preprocessing import prepare_stress_data
    from src.explain import (build_shap_explainer, plot_global_summary,
                          plot_shap_bar, explain_one_student)
    from src.config import (STRESS_PIPELINE_PATH, STRESS_FEATURE_NAMES_PATH,
                        STRESS_CLASSES, BURNOUT_PIPELINE_PATH,
                        BURNOUT_FEATURE_NAMES_PATH, BURNOUT_CLASSES,
                        BURNOUT_CSV, ensure_directories)
    import joblib

    ensure_directories()

    # Stress explainability
    if STRESS_PIPELINE_PATH.exists() and STRESS_FEATURE_NAMES_PATH.exists():
        print("\n[explain] Stress model ...")
        pipeline     = joblib.load(STRESS_PIPELINE_PATH)
        feat_names   = joblib.load(STRESS_FEATURE_NAMES_PATH)
        df           = load_stress()
        X_tr, X_te, y_tr, y_te = prepare_stress_data(df)

        explainer, X_bg = build_shap_explainer(pipeline, X_tr, feat_names)
        plot_global_summary(explainer, X_bg, feat_names, STRESS_CLASSES, "stress")
        plot_shap_bar(explainer, X_bg, feat_names, STRESS_CLASSES, "stress")
        explain_one_student(pipeline, explainer, X_te.iloc[[0]], feat_names,
                             STRESS_CLASSES, "stress", student_idx=0)
        print("[explain] Stress SHAP plots saved.")
    else:
        print("[explain] Stress model not found. Run 'python main.py train' first.")

    # Burnout explainability
    if BURNOUT_PIPELINE_PATH.exists() and BURNOUT_FEATURE_NAMES_PATH.exists() and BURNOUT_CSV.exists():
        print("\n[explain] Burnout model ...")
        from src.data_loader import load_burnout
        from src.preprocessing import prepare_burnout_data
        pipeline   = joblib.load(BURNOUT_PIPELINE_PATH)
        feat_names = joblib.load(BURNOUT_FEATURE_NAMES_PATH)
        df_b       = load_burnout()
        X_tr, X_te, y_tr, y_te = prepare_burnout_data(df_b)

        explainer, X_bg = build_shap_explainer(pipeline, X_tr, feat_names)
        plot_global_summary(explainer, X_bg, feat_names, BURNOUT_CLASSES, "burnout")
        plot_shap_bar(explainer, X_bg, feat_names, BURNOUT_CLASSES, "burnout")
        explain_one_student(pipeline, explainer, X_te.iloc[[0]], feat_names,
                             BURNOUT_CLASSES, "burnout", student_idx=0)
        print("[explain] Burnout SHAP plots saved.")
    else:
        print("[explain] Burnout model/data not found -- skipping.")


def cmd_test(args):
    """Run the pytest suite."""
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        cwd=Path(__file__).parent,
    )
    sys.exit(result.returncode)


# ─────────────────────────────────────────────────────────────────────────────
# CLI parser
# ─────────────────────────────────────────────────────────────────────────────

def cmd_serve(args):
    """Launch the FastAPI backend server."""
    import uvicorn
    print("\n[main] Launching FastAPI backend at http://127.0.0.1:8000 ...")
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Student Stress & Burnout Predictor -- CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect_stress", help="Phase 1 - Inspect Kaggle stress dataset")

    eda_p = sub.add_parser("eda", help="Phase 3 - Exploratory Data Analysis")
    eda_p.add_argument("--target", choices=["stress", "burnout", "both"],
                        default="stress", help="Which dataset to analyse (default: stress)")

    train_p = sub.add_parser("train", help="Phase 5 - Train models")
    train_p.add_argument("--target", choices=["stress", "burnout", "both"],
                          default="both", help="Which model to train (default: both)")

    sub.add_parser("evaluate", help="Phase 6 - Evaluate saved models")
    sub.add_parser("explain",  help="Phase 8 - SHAP explanations")
    sub.add_parser("test",     help="Phase 12 - Run pytest test suite")
    sub.add_parser("serve",    help="Launch FastAPI REST backend")

    return p


COMMANDS = {
    "inspect_stress": cmd_inspect_stress,
    "eda":            cmd_eda,
    "train":          cmd_train,
    "evaluate":       cmd_evaluate,
    "explain":        cmd_explain,
    "test":           cmd_test,
    "serve":          cmd_serve,
}


if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()
    COMMANDS[args.command](args)
