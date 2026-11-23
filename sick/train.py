# Fine-tune BART-large-XSum as SICK, SICK++ or a plain BART-large baseline without commonsense.
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sick_lib.common import environment_info, gpu_peak_memory_gb, save_json, set_seed  # noqa: E402
from sick_lib.data import read_jsonl  # noqa: E402
from sick_lib.metrics import rouge_scores  # noqa: E402
from sick_lib.modeling import BartForConditionalGenerationDualDecoder, resize_like_upstream  # noqa: E402

from transformers import (AutoTokenizer, BartForConditionalGeneration, Seq2SeqTrainer,  # noqa: E402
                          Seq2SeqTrainingArguments, TrainerCallback)
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("1", "true", "yes", "y"):
        return True
    if v.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "sick", "sickpp"], required=True)
    ap.add_argument("--data_dir", required=True, help="output folder of build_inputs.py")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model_name", default="facebook/bart-large-xsum")
    # optimisation (paper / upstream defaults)
    ap.add_argument("--epochs", type=float, default=20)
    ap.add_argument("--max_steps", type=int, default=-1, help="overrides --epochs when > 0")
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--warmup_steps", type=int, default=600)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--adam_eps", type=float, default=1e-12)
    ap.add_argument("--max_grad_norm", type=float, default=0.1)
    ap.add_argument("--scheduler", default="polynomial")
    ap.add_argument("--optim", default="adamw_torch",
                    help="adamw_torch (default) or adamw_bnb_8bit if a T4 runs out of memory")
    ap.add_argument("--total_batch_size", type=int, default=32)
    ap.add_argument("--per_device_batch_size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=516)
    ap.add_argument("--fp16", type=str2bool, default=None, help="default: on when CUDA is available")
    ap.add_argument("--gradient_checkpointing", type=str2bool, default=True)
    # sequence lengths / labels
    ap.add_argument("--encoder_max_len", type=int, default=1024)
    ap.add_argument("--decoder_max_len", type=int, default=100)
    ap.add_argument("--label_padding", choices=["upstream", "ignore"], default="upstream",
                    help="upstream: labels padded to decoder_max_len with <pad>, and the pads count "
                         "in the loss (original code). ignore: pads set to -100 (standard HF).")
    # SICK++
    ap.add_argument("--cs_loss_weight", type=float, default=0.5)
    ap.add_argument("--extra_decoder_init", choices=["random", "copy"], default="random",
                    help="random = effective upstream behaviour; copy = upstream intention")
    # evaluation during training (upstream: SICK evaluates each epoch, SICK++ does not)
    ap.add_argument("--eval_strategy", choices=["auto", "epoch", "no"], default="auto")
    ap.add_argument("--eval_beams", type=int, default=5)
    ap.add_argument("--eval_batch_size", type=int, default=4)
    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--max_eval_samples", type=int, default=None)
    # run control
    ap.add_argument("--max_hours", type=float, default=None,
                    help="stop cleanly and save a checkpoint after this many hours (Kaggle: 11)")
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in output_dir")
    ap.add_argument("--cleanup_checkpoints", action="store_true",
                    help="delete checkpoint-* folders after final_model is saved")
    ap.add_argument("--probe", action="store_true",
                    help="memory check: 3 optimizer steps on the longest training samples, nothing saved")
    ap.add_argument("--logging_steps", type=int, default=50)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--disable_tqdm", action="store_true", help="plain log lines (better for Kaggle logs)")
    return ap.parse_args()


# data
class SummarizationDataset(Dataset):
    def __init__(self, rows, tok, input_field, enc_len, dec_len, label_padding, with_cs):
        self.items = []
        enc = tok([r[input_field] for r in rows], truncation=True, max_length=enc_len)
        pad_kw = {"padding": "max_length"} if label_padding == "upstream" else {}
        lab = tok(text_target=[r["summary"] for r in rows], truncation=True, max_length=dec_len, **pad_kw)
        cs = (tok(text_target=[r.get("target_cs", "") for r in rows], truncation=True,
                  max_length=dec_len, **pad_kw) if with_cs else None)
        for i in range(len(rows)):
            item = {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
                    "labels": lab["input_ids"][i]}
            if cs is not None:
                item["extra_labels"] = cs["input_ids"][i]
            self.items.append(item)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class Collator:
    # Dynamic padding of inputs; labels padded as --label_padding says.

    def __init__(self, pad_id, label_padding, multiple=8):
        self.pad_id, self.label_padding, self.multiple = pad_id, label_padding, multiple

    def _pad(self, seqs, value):
        n = max(len(s) for s in seqs)
        if self.multiple:
            n = ((n + self.multiple - 1) // self.multiple) * self.multiple
        return torch.tensor([s + [value] * (n - len(s)) for s in seqs], dtype=torch.long)

    def __call__(self, batch):
        out = {"input_ids": self._pad([b["input_ids"] for b in batch], self.pad_id),
               "attention_mask": self._pad([b["attention_mask"] for b in batch], 0)}
        for key in ("labels", "extra_labels"):
            if key in batch[0]:
                if self.label_padding == "upstream":
                    out[key] = torch.tensor([b[key] for b in batch], dtype=torch.long)
                else:
                    t = self._pad([b[key] for b in batch], -100)
                    out[key] = t
        return out


# trainer pieces
class SickTrainer(Seq2SeqTrainer):
    def __init__(self, *args, cs_loss_weight=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.cs_loss_weight = cs_loss_weight
        self._acc = [0.0, 0.0, 0]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "extra_labels" not in inputs or not model.training:
            inputs = {k: v for k, v in inputs.items() if k != "extra_labels"}
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)
        outputs = model(**inputs)
        # upstream DualDecoderTrainer: backward(loss1) + backward(0.5 * loss2) == backward(sum)
        loss = outputs.loss + self.cs_loss_weight * outputs.extra_loss
        self._acc[0] += outputs.loss.detach().float().item()
        self._acc[1] += outputs.extra_loss.detach().float().item()
        self._acc[2] += 1
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if self._acc[2] and "loss" in logs:
            logs["loss_summary"] = round(self._acc[0] / self._acc[2], 4)
            logs["loss_commonsense"] = round(self._acc[1] / self._acc[2], 4)
            self._acc = [0.0, 0.0, 0]
        super().log(logs, *args, **kwargs)


class TimeBudget(TrainerCallback):
    # Stop and save before the Kaggle session limit.

    def __init__(self, hours):
        self.limit = None if hours is None else hours * 3600
        self.t0 = None
        self.triggered = False

    def on_train_begin(self, args, state, control, **kw):
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **kw):
        if self.limit is None or state.global_step % 10:
            return
        flag = torch.tensor([1.0 if time.time() - self.t0 > self.limit else 0.0], device=args.device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(flag, 0)
        if flag.item() > 0:
            control.should_training_stop = True
            control.should_save = True
            self.triggered = True


class ElapsedTracker(TrainerCallback):
    # Training time summed over sessions (saved in checkpoints).

    FILE = "elapsed_train_seconds.json"

    def __init__(self, previous=0.0):
        self.previous, self.t0 = previous, None

    def total(self):
        return self.previous + (time.time() - self.t0 if self.t0 else 0.0)

    def on_train_begin(self, args, state, control, **kw):
        self.t0 = time.time()

    def on_save(self, args, state, control, **kw):
        d = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if state.is_world_process_zero and os.path.isdir(d):
            save_json(os.path.join(d, self.FILE), {"seconds": round(self.total(), 1),
                                                    "global_step": state.global_step})

    @classmethod
    def previous_seconds(cls, checkpoint):
        path = os.path.join(checkpoint or "", cls.FILE)
        if checkpoint and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return float(json.load(f)["seconds"])
        return 0.0


class EpochTimer(TrainerCallback):
    def __init__(self):
        self.epochs, self._t = [], None

    def on_epoch_begin(self, args, state, control, **kw):
        self._t = time.time()

    def on_epoch_end(self, args, state, control, **kw):
        if self._t is not None:
            sec = time.time() - self._t
            self.epochs.append({"epoch": round(state.epoch or 0, 3), "seconds": round(sec, 1),
                                "global_step": state.global_step})
            if state.is_world_process_zero:
                left = (args.num_train_epochs - (state.epoch or 0)) * sec / 3600
                print(f"[epoch {state.epoch:.2f}] {sec / 60:.1f} min/epoch (training only), "
                      f"about {left:.1f} h left at this speed", flush=True)


def main():
    args = parse_args()
    if args.resume:
        # torch >= 2.6 loads with weights_only=True by default; transformers 4.46 stores numpy RNG
        # state in rng_state.pth, which that mode refuses. Only our own checkpoints are loaded here.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    set_seed(args.seed)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    use_cuda = torch.cuda.is_available()
    fp16 = use_cuda if args.fp16 is None else args.fp16
    if args.total_batch_size % (args.per_device_batch_size * world):
        raise SystemExit("total_batch_size must be divisible by per_device_batch_size * n_gpus")
    grad_acc = args.total_batch_size // (args.per_device_batch_size * world)
    eval_strategy = args.eval_strategy
    if eval_strategy == "auto":
        eval_strategy = "no" if args.mode == "sickpp" else "epoch"

    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    final_dir = os.path.join(args.output_dir, "final_model")
    os.makedirs(ckpt_dir, exist_ok=True)

    # tokenizer + model
    tok = AutoTokenizer.from_pretrained(args.model_name)
    base = BartForConditionalGeneration.from_pretrained(args.model_name)
    if args.mode in ("sick", "sickpp"):
        tok.add_special_tokens({"additional_special_tokens": ["<I>", "</I>"]})
        resize_like_upstream(base, len(tok))  # upstream: normal(0, 0.02) init of the 2 new rows
    if args.mode == "sickpp":
        model = BartForConditionalGenerationDualDecoder.from_base(base, init=args.extra_decoder_init,
                                                                  seed=args.seed)
        del base
    else:
        model = base
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"mode={args.mode} params={n_params / 1e6:.1f}M vocab={len(tok)} world={world} "
              f"per_device={args.per_device_batch_size} grad_acc={grad_acc} fp16={fp16}")
        print("generation config:", model.generation_config.to_dict())

    # data
    input_field = "dialogue" if args.mode == "base" else "input_text"
    train_rows = read_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    val_rows = read_jsonl(os.path.join(args.data_dir, "validation.jsonl"))
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    if args.probe:  # worst case for memory: the longest inputs and targets
        train_rows = sorted(train_rows, key=lambda r: -(len(r[input_field]) + len(r.get("target_cs", ""))))
        train_rows = train_rows[: args.total_batch_size * 3]
        args.max_steps, eval_strategy, args.warmup_steps = 3, "no", 0
    if args.max_eval_samples:
        val_rows = val_rows[: args.max_eval_samples]
    train_ds = SummarizationDataset(train_rows, tok, input_field, args.encoder_max_len, args.decoder_max_len,
                                    args.label_padding, with_cs=args.mode == "sickpp")
    val_ds = SummarizationDataset(val_rows, tok, input_field, args.encoder_max_len, args.decoder_max_len,
                                  args.label_padding, with_cs=False)
    collator = Collator(tok.pad_token_id, args.label_padding)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds = np.where(preds != -100, preds, tok.pad_token_id)
        labels = np.where(labels != -100, labels, tok.pad_token_id)
        dp = tok.batch_decode(preds, skip_special_tokens=True)
        dl = tok.batch_decode(labels, skip_special_tokens=True)
        agg = rouge_scores(dp, dl)["aggregate"]
        res = {k: v["mid"] for k, v in agg.items()}
        res["gen_len"] = float(np.mean([np.count_nonzero(p != tok.pad_token_id) for p in preds]))
        return {k: round(v, 4) for k, v in res.items()}

    targs = Seq2SeqTrainingArguments(
        output_dir=ckpt_dir,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=grad_acc,
        learning_rate=args.lr, weight_decay=args.weight_decay,
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=args.adam_eps,
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type=args.scheduler, warmup_steps=args.warmup_steps,
        optim=args.optim, fp16=fp16, seed=args.seed, data_seed=args.seed,
        eval_strategy=eval_strategy, save_strategy="no" if args.probe else "epoch",
        logging_strategy="steps", logging_steps=args.logging_steps, logging_first_step=True,
        save_total_limit=1, save_safetensors=True,
        load_best_model_at_end=eval_strategy == "epoch",
        metric_for_best_model="eval_rouge1" if eval_strategy == "epoch" else None,
        greater_is_better=True if eval_strategy == "epoch" else None,
        predict_with_generate=True, generation_max_length=args.decoder_max_len,
        generation_num_beams=args.eval_beams,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        report_to=[], remove_unused_columns=False, label_names=["labels"],
        dataloader_num_workers=args.num_workers, ddp_find_unused_parameters=False,
        disable_tqdm=args.disable_tqdm,
    )
    resume = get_last_checkpoint(ckpt_dir) if args.resume else None
    if rank == 0 and args.resume:
        print("resume from:", resume)
    budget, epoch_timer = TimeBudget(args.max_hours), EpochTimer()
    elapsed = ElapsedTracker(ElapsedTracker.previous_seconds(resume))
    trainer = SickTrainer(
        model=model, args=targs, train_dataset=train_ds,
        eval_dataset=val_ds if eval_strategy == "epoch" else None,
        data_collator=collator, processing_class=tok,
        compute_metrics=compute_metrics if eval_strategy == "epoch" else None,
        callbacks=[budget, epoch_timer, elapsed], cs_loss_weight=args.cs_loss_weight,
    )
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    train_seconds = time.time() - t0

    if args.probe:
        if trainer.is_world_process_zero():
            print(f"PROBE OK: peak GPU memory (GB) rank0 = {gpu_peak_memory_gb()}, "
                  f"{train_seconds:.0f}s for 3 steps of {args.total_batch_size} samples")
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        return
    # save
    if args.mode == "sickpp":
        if trainer.is_world_process_zero():
            summarizer = trainer.model.export_summarizer()
            summarizer.save_pretrained(final_dir)
    else:
        trainer.save_model(final_dir)  # best checkpoint when eval_strategy == epoch
    if trainer.is_world_process_zero():
        tok.save_pretrained(final_dir)
        summary = {
            "mode": args.mode, "args": vars(args), "world_size": world, "grad_acc": grad_acc,
            "fp16": fp16, "eval_strategy": eval_strategy, "params_total": n_params,
            # all sessions (resume) / this session only
            "train_runtime_s": round(elapsed.previous + train_seconds, 1),
            "train_runtime_this_session_s": round(train_seconds, 1), "train_metrics": result.metrics,
            "global_step": trainer.state.global_step, "epochs_done": trainer.state.epoch,
            "stopped_by_time_budget": budget.triggered,
            "resumed_from": resume,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric": trainer.state.best_metric,
            "epoch_times": epoch_timer.epochs,
            "peak_gpu_mem_gb_rank0": gpu_peak_memory_gb(),  # this process's GPU only
            "environment": environment_info(),
        }
        save_json(os.path.join(args.output_dir, "train_summary.json"), summary)
        save_json(os.path.join(args.output_dir, "log_history.json"), trainer.state.log_history)
        print(json.dumps({k: summary[k] for k in ("train_runtime_s", "global_step", "epochs_done",
                                                  "stopped_by_time_budget", "best_metric",
                                                  "peak_gpu_mem_gb_rank0")}, indent=2))
        if args.cleanup_checkpoints and not budget.triggered:
            for d in glob.glob(os.path.join(ckpt_dir, "checkpoint-*")):
                shutil.rmtree(d, ignore_errors=True)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
