import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request
import zipfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SICK_DIR = os.path.dirname(os.path.abspath(__file__))
COMET_MODEL_URL = "https://storage.googleapis.com/ai2-mosaic-public/projects/mosaic-kgs/comet-atomic_2020_BART.zip"
ALL_STEPS = ["commonsense", "build_inputs", "train_sick", "train_sickpp", "train_base", "eval", "export"]
DEFAULT_STEPS = ["commonsense", "build_inputs", "train_sick", "train_sickpp", "eval", "export"]


def parse_args():
    ap = argparse.ArgumentParser(
        description="Run the full SICK / SICK++ pipeline sequentially on a local machine."
    )
    ap.add_argument(
        "--steps",
        default="all",
        help="comma-separated steps from: commonsense,build_inputs,train_sick,train_sickpp,train_base,eval,export (default: all)",
    )
    ap.add_argument(
        "--from_step",
        choices=ALL_STEPS,
        default=None,
        help="run sequentially starting from this step",
    )
    ap.add_argument("--include_base", action="store_true", help="also train and evaluate BART-xsum without commonsense")
    ap.add_argument("--skip_existing", action="store_true", help="skip steps whose output files already exist")
    ap.add_argument("--dry_run", action="store_true", help="print commands in order without running them")

    ap.add_argument("--samsum", default="data/samsum")
    ap.add_argument("--comet_model", default="data/comet-atomic_2020_BART")
    ap.add_argument("--comet_dir", default="data/COMET_data")
    ap.add_argument("--data_dir", default="data/sick_comet")
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--pred_dir", default="../predictions")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--model_name", default="facebook/bart-large-xsum")
    ap.add_argument("--variant", choices=["comet", "paracomet"], default="comet")
    ap.add_argument("--train_limit", type=int, default=None, help="optional subset size for generate_commonsense.py")

    ap.add_argument("--epochs", type=float, default=20)
    ap.add_argument("--total_batch_size", type=int, default=32)
    ap.add_argument("--per_device_batch_size", type=int, default=8)
    ap.add_argument("--comet_batch_size", type=int, default=64)
    ap.add_argument("--eval_batch_size", type=int, default=8)
    ap.add_argument("--num_beams", type=int, default=20)
    ap.add_argument("--optim", default="adamw_torch", help="adamw_torch (paper default) or adamw_bnb_8bit")
    ap.add_argument("--seed", type=int, default=516)
    ap.add_argument("--nproc", type=int, default=1, help="number of GPUs for torchrun on Linux (1 = direct python)")
    ap.add_argument("--num_workers", type=int, default=0 if os.name == "nt" else 4)
    ap.add_argument("--resume", action="store_true", help="resume training if checkpoints exist")
    ap.add_argument("--keep_checkpoints", action="store_true", help="keep intermediate checkpoint-* folders after training")
    ap.add_argument("--no_ablation", action="store_true", help="skip eval_no_cs (test without commonsense)")
    ap.add_argument("--eval_fp16", action="store_true", help="run test generation in fp16")
    ap.add_argument("--skip_bertscore", action="store_true", help="skip BERTScore during test evaluation")
    return ap.parse_args()


def resolve_steps(args):
    base_order = list(DEFAULT_STEPS)
    if args.include_base:
        base_order.insert(base_order.index("eval"), "train_base")

    if args.steps != "all":
        chosen = [s.strip() for s in args.steps.split(",") if s.strip()]
        invalid = [s for s in chosen if s not in ALL_STEPS]
        if invalid:
            raise ValueError(f"Unknown step(s): {', '.join(invalid)}")
        order = chosen
    else:
        order = base_order

    if args.from_step:
        if args.from_step not in order:
            raise ValueError(f"--from_step {args.from_step!r} is not in selected steps: {order}")
        order = order[order.index(args.from_step):]
    return order


def abs_in_sick(rel_path):
    return rel_path if os.path.isabs(rel_path) else os.path.join(SICK_DIR, rel_path)


def format_cmd(cmd):
    parts = ["python" if str(x) == sys.executable else str(x) for x in cmd]
    return " ".join(shlex.quote(p) for p in parts)


def run_cmd(cmd, dry_run=False):
    print("$", format_cmd(cmd), flush=True)
    if dry_run:
        return
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    rc = subprocess.call([str(x) for x in cmd], cwd=SICK_DIR, env=env)
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {format_cmd(cmd)}")


def cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def ensure_comet_model(model_dir_rel, dry_run=False):
    model_dir = abs_in_sick(model_dir_rel)
    if os.path.exists(os.path.join(model_dir, "config.json")):
        print(f"[ok] COMET checkpoint found: {model_dir_rel}", flush=True)
        return
    if dry_run:
        print(f"[dry_run] download and extract {COMET_MODEL_URL} -> {model_dir_rel}", flush=True)
        return

    parent = os.path.dirname(model_dir) or SICK_DIR
    os.makedirs(parent, exist_ok=True)
    zip_path = os.path.join(parent, "comet-atomic_2020_BART.zip")
    print(f"Downloading COMET checkpoint to {zip_path} ...", flush=True)
    urllib.request.urlretrieve(COMET_MODEL_URL, zip_path)
    tmp_dir = os.path.join(parent, "_comet_extract_tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)
    os.remove(zip_path)

    found = None
    for root, _, files in os.walk(tmp_dir):
        if "config.json" in files:
            found = root
            break
    if not found:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise FileNotFoundError("Extracted COMET archive does not contain config.json")
    if os.path.exists(model_dir):
        shutil.rmtree(model_dir)
    shutil.move(found, model_dir)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[ok] Extracted COMET checkpoint to {model_dir_rel}", flush=True)


def plot_curves(run_dir_rel):
    run_dir = abs_in_sick(run_dir_rel)
    hist_path = os.path.join(run_dir, "log_history.json")
    if not os.path.exists(hist_path):
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    with open(hist_path, encoding="utf-8") as f:
        hist = json.load(f)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for key in ("loss", "loss_summary", "loss_commonsense"):
        pts = [(h["step"], h[key]) for h in hist if key in h]
        if pts:
            ax[0].plot(*zip(*pts), label=key)
    ax[0].set_xlabel("step")
    ax[0].set_title("train loss")
    if ax[0].has_data():
        ax[0].legend()
    pts = [(h["epoch"], h["eval_rouge1"]) for h in hist if "eval_rouge1" in h]
    if pts:
        ax[1].plot(*zip(*pts), marker="o")
        ax[1].set_xlabel("epoch")
        ax[1].set_title("validation ROUGE-1 (beam 5)")
    else:
        ax[1].set_title("no per-epoch validation")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "curves.png"), dpi=120)
    plt.close(fig)


def train_launcher(args):
    if args.nproc > 1:
        if os.name == "nt":
            raise RuntimeError("torchrun multi-GPU is not supported on Windows; use --nproc 1")
        return ["torchrun", "--nproc_per_node", str(args.nproc)]
    return [sys.executable]


def run_train_step(args, mode):
    run_dir = f"{args.runs_dir}/{mode}"
    marker = os.path.join(abs_in_sick(run_dir), "final_model", "config.json")
    if args.skip_existing and os.path.exists(marker):
        print(f"[skip] train_{mode}: found {run_dir}/final_model/config.json", flush=True)
        return
    cmd = train_launcher(args) + [
        "train.py",
        "--mode", mode,
        "--data_dir", args.data_dir,
        "--output_dir", run_dir,
        "--model_name", args.model_name,
        "--epochs", str(args.epochs),
        "--total_batch_size", str(args.total_batch_size),
        "--per_device_batch_size", str(args.per_device_batch_size),
        "--optim", args.optim,
        "--seed", str(args.seed),
        "--num_workers", str(args.num_workers),
    ]
    if args.resume:
        cmd.append("--resume")
    if not args.keep_checkpoints:
        cmd.append("--cleanup_checkpoints")
    run_cmd(cmd, dry_run=args.dry_run)
    if not args.dry_run:
        plot_curves(run_dir)


def run_eval_step(args, active_models):
    py = sys.executable
    names = {"sick": "SICK", "sickpp": "SICK++", "base": "BART-xsum"}
    for mode in active_models:
        run_dir = f"{args.runs_dir}/{mode}"
        model_dir = f"{run_dir}/final_model"
        field = "dialogue" if mode == "base" else "input_text"
        jobs = [(field, f"{run_dir}/eval", names[mode])]
        if not args.no_ablation and mode != "base":
            jobs.append(("dialogue", f"{run_dir}/eval_no_cs", f"{names[mode]} (no commonsense at test)"))
        for input_field, out_dir, label in jobs:
            marker = os.path.join(abs_in_sick(out_dir), "metrics.json")
            if args.skip_existing and os.path.exists(marker):
                print(f"[skip] eval ({label}): found {out_dir}/metrics.json", flush=True)
                continue
            cmd = [
                py, "evaluate_test.py",
                "--model_dir", model_dir,
                "--data_dir", args.data_dir,
                "--input_field", input_field,
                "--out_dir", out_dir,
                "--num_beams", str(args.num_beams),
                "--batch_size", str(args.eval_batch_size),
                "--name", label,
            ]
            if args.eval_fp16:
                cmd.append("--fp16")
            if args.skip_bertscore:
                cmd.append("--skip_bertscore")
            run_cmd(cmd, dry_run=args.dry_run)


def run_export_step(args, active_models):
    py = sys.executable
    names = {"sick": "SICK", "sickpp": "SICK++", "base": "BART-xsum"}
    samsum_test = f"{args.samsum}/test.jsonl"

    export_cmd = [py, "export_deliverables.py", "--samsum_test", samsum_test,
                  "--pred_dir", args.pred_dir, "--log_dir", args.results_dir]
    summary_cmd = [py, "summarize_results.py", "--variant", args.variant,
                   "--out", f"{args.results_dir}/results.md"]
    breakdown_cmd = [py, "error_analysis.py", "breakdown", "--samsum_test", samsum_test,
                     "--out_dir", args.results_dir]

    for mode in active_models:
        run_dir = f"{args.runs_dir}/{mode}"
        export_cmd += ["--run", f"{mode}={run_dir}"]
        summary_cmd += ["--run", f"{names[mode]}={run_dir}"]
        breakdown_cmd += ["--pred", f"{mode}={args.pred_dir}/{mode}.jsonl"]

    run_cmd(export_cmd, dry_run=args.dry_run)
    run_cmd(summary_cmd, dry_run=args.dry_run)
    run_cmd(breakdown_cmd, dry_run=args.dry_run)


def main():
    args = parse_args()
    steps = resolve_steps(args)
    active_models = ["sick", "sickpp"] + (["base"] if args.include_base or "train_base" in steps else [])
    py = sys.executable

    print(f"Pipeline steps: {', '.join(steps)}", flush=True)
    for idx, step in enumerate(steps, 1):
        print(f"\n[{idx}/{len(steps)}] Step: {step}", flush=True)
        if step == "commonsense":
            marker = os.path.join(abs_in_sick(args.comet_dir), "generation_info.json")
            if args.skip_existing and os.path.exists(marker):
                print(f"[skip] commonsense: found {args.comet_dir}/generation_info.json", flush=True)
                continue
            ensure_comet_model(args.comet_model, dry_run=args.dry_run)
            cmd = [
                py, "generate_commonsense.py",
                "--samsum", args.samsum,
                "--comet_model", args.comet_model,
                "--out", args.comet_dir,
                "--batch_size", str(args.comet_batch_size),
            ]
            if args.dry_run or cuda_available():
                cmd.append("--fp16")
            if args.train_limit:
                cmd += ["--train_limit", str(args.train_limit)]
            run_cmd(cmd, dry_run=args.dry_run)

        elif step == "build_inputs":
            marker = os.path.join(abs_in_sick(args.data_dir), "build_stats.json")
            if args.skip_existing and os.path.exists(marker):
                print(f"[skip] build_inputs: found {args.data_dir}/build_stats.json", flush=True)
                continue
            cmd = [
                py, "build_inputs.py",
                "--samsum", args.samsum,
                "--comet_dir", args.comet_dir,
                "--variant", args.variant,
                "--selector", "sbert",
                "--out", args.data_dir,
                "--tokenizer", args.model_name,
            ]
            if args.variant == "comet":
                cmd.append("--drop_missing")
            run_cmd(cmd, dry_run=args.dry_run)

        elif step == "train_sick":
            run_train_step(args, "sick")
        elif step == "train_sickpp":
            run_train_step(args, "sickpp")
        elif step == "train_base":
            run_train_step(args, "base")
        elif step == "eval":
            run_eval_step(args, active_models)
        elif step == "export":
            run_export_step(args, active_models)

    print("\nPipeline finished.", flush=True)


if __name__ == "__main__":
    main()
