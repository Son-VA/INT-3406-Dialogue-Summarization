import argparse
import sys
from pathlib import Path

import gradio as gr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from baselines.extractive import lead_3
from eval.io_utils import SAMSUM_TEST, load_pred_map, read_jsonl

INSTRUCTDS_PROMPT = (
    "###Instruction:\n"
    "Please summarize the following dialogue from SAMSum dataset.\n"
    "### Input:\n"
)


def normalize_dialogue(text):
    return text.replace("\r\n", "\n").strip()


class LiveModel:
    def __init__(self, model_path, prompt_prefix="", allow_fp16=False, device_map=None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        use_cuda = torch.cuda.is_available()
        self.prompt_prefix = prompt_prefix
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # Flan-T5 overflows in fp16; allow fp16 only for BART when bf16 is unavailable.
        if use_cuda:
            if torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            elif allow_fp16:
                dtype = torch.float16
            else:
                dtype = torch.float32
            kwargs = {"torch_dtype": dtype}
            if device_map is not None:
                kwargs["device_map"] = device_map
        else:
            kwargs = {}
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path, **kwargs)
        if use_cuda and device_map is None:
            model = model.to("cuda:0")
        self.model = model.eval()
        self.device = next(self.model.parameters()).device

    def summarize(self, dialogue, max_new_tokens=128, num_beams=4):
        import torch

        cleaned = dialogue.strip()
        text = f"{self.prompt_prefix}{cleaned}\n" if self.prompt_prefix else cleaned
        enc = self.tokenizer(text, max_length=1024, truncation=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(**enc, num_beams=num_beams, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()


def load_optional_preds(pred_dir, name):
    path = pred_dir / f"{name}.jsonl"
    return load_pred_map(path) if path.is_file() else {}


def build_demo(test_path, pred_dir, bart_path, instructds_path):
    test_rows = read_jsonl(test_path)
    dialogue_to_row = {normalize_dialogue(r["dialogue"]): r for r in test_rows}
    id_to_row = {str(r["id"]): r for r in test_rows}

    cached = {
        k: load_optional_preds(pred_dir, k)
        for k in ("bart_large", "sbart", "sick", "instructds")
    }
    live_bart = LiveModel(bart_path, allow_fp16=True) if bart_path else None
    instruct_map = None
    if instructds_path:
        import torch
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            instruct_map = "auto"
    live_instruct = (
        LiveModel(instructds_path, prompt_prefix=INSTRUCTDS_PROMPT, device_map=instruct_map)
        if instructds_path
        else None
    )

    def get_cached(key, sid, reason):
        if sid is None:
            return reason
        if not cached[key]:
            return f"Chưa có predictions/{key}.jsonl"
        return cached[key].get(sid, f"Không thấy id {sid}")

    def run_compare(dialogue):
        norm = normalize_dialogue(dialogue)
        if not norm:
            return "", "", "", "", "", ""

        matched = dialogue_to_row.get(norm)
        sid = str(matched["id"]) if matched else None
        ref = matched["summary"] if matched else "Hội thoại tự nhập (không có bản tham chiếu SAMSum)"
        lead_out = lead_3(norm)

        if live_bart:
            bart_out = live_bart.summarize(norm)
        else:
            bart_out = get_cached("bart_large", sid, "Chưa nạp --bart_model cho hội thoại tự nhập")

        sbart_out = get_cached("sbart", sid, "Chỉ hỗ trợ mẫu test (cần tiền xử lý đồ thị)")
        sick_out = get_cached("sick", sid, "Chỉ hỗ trợ mẫu test (cần tri thức thường thức COMET)")

        if live_instruct:
            instruct_out = live_instruct.summarize(norm)
        else:
            instruct_out = get_cached("instructds", sid, "Chưa nạp --instructds_model cho hội thoại tự nhập")

        return ref, lead_out, bart_out, sbart_out, sick_out, instruct_out

    def load_by_id(sid):
        row = id_to_row.get(sid)
        return row["dialogue"] if row else ""

    sample_ids = [str(r["id"]) for r in test_rows[:50]]
    examples = [[r["dialogue"]] for r in test_rows[:8]]

    with gr.Blocks(title="Demo Tóm tắt Hội thoại SAMSum") as demo:
        gr.Markdown(
            "# Demo Tóm tắt Hội thoại SAMSum\n"
            "Chọn một hội thoại từ tập test để xem đầu ra của tất cả mô hình, "
            "hoặc nhập hội thoại mới để chạy trực tiếp BART-large / InstructDS."
        )

        with gr.Row():
            sample_dd = gr.Dropdown(choices=sample_ids, value=sample_ids[0], label="ID hội thoại test")
            btn_load = gr.Button("Nạp hội thoại")

        inp = gr.Textbox(lines=9, label="Hội thoại đầu vào")
        btn_run = gr.Button("Tóm tắt", variant="primary")

        with gr.Row():
            out_ref = gr.Textbox(lines=3, label="Tham chiếu")
            out_lead = gr.Textbox(lines=3, label="Lead-3")

        with gr.Row():
            out_bart = gr.Textbox(lines=4, label="BART-large")
            out_sbart = gr.Textbox(lines=4, label="S-BART")

        with gr.Row():
            out_sick = gr.Textbox(lines=4, label="SICK")
            out_instruct = gr.Textbox(lines=4, label="InstructDS")

        outs = [out_ref, out_lead, out_bart, out_sbart, out_sick, out_instruct]
        btn_load.click(fn=load_by_id, inputs=sample_dd, outputs=inp)
        btn_run.click(fn=run_compare, inputs=inp, outputs=outs)
        gr.Examples(examples=examples, inputs=inp, label="Ví dụ mẫu từ tập test")

    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=SAMSUM_TEST)
    ap.add_argument("--pred_dir", type=Path, default=REPO_ROOT / "predictions")
    ap.add_argument("--bart_model", default=None)
    ap.add_argument("--instructds_model", default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    demo = build_demo(args.test, args.pred_dir, args.bart_model, args.instructds_model)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
