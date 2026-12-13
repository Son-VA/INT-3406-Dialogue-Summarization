import argparse
import json
import pickle
import random
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

SEP = " </s><s> "

RELATIONS = [
    "Comment",
    "Clarification_question",
    "Elaboration",
    "Acknowledgement",
    "Continuation",
    "Explanation",
    "Conditional",
    "Question-answer_pair",
    "Alternation",
    "Q-Elab",
    "Result",
    "Background",
    "Narration",
    "Correction",
    "Parallel",
    "Contrast",
]

REL_TO_ID = {name: idx + 1 for idx, name in enumerate(RELATIONS)}
SELF_LOOP_ID = 17


def iter_stac_gold_pairs(stac_path):
    path = Path(stac_path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = sorted(n for n in zf.namelist() if "/discourse/GOLD/" in n and n.endswith(".aa"))
            for aa_name in names:
                ac_name = aa_name[:-3] + ".ac"
                if ac_name not in zf.namelist():
                    continue
                parts = aa_name.split("/")
                game_id = parts[parts.index("discourse") - 1]
                yield game_id, zf.read(aa_name), zf.read(ac_name).decode("utf-8", errors="replace")
        return

    for aa_file in sorted(path.rglob("*.aa")):
        parts = aa_file.parts
        if "discourse" not in parts or "GOLD" not in parts:
            continue
        ac_file = aa_file.with_suffix(".ac")
        if not ac_file.is_file():
            continue
        game_id = parts[parts.index("discourse") - 1]
        yield game_id, aa_file.read_bytes(), ac_file.read_text(encoding="utf-8", errors="replace")

# Resolve a CDU schema to its earliest Segment EDU
def resolve_schema_head(item_id, segments, schemas, visited=None):
    if item_id in segments:
        return item_id
    if item_id not in schemas:
        return None
    if visited is None:
        visited = set()
    if item_id in visited:
        return None
    visited.add(item_id)
    candidates = []
    for member_id in schemas[item_id]:
        resolved = resolve_schema_head(member_id, segments, schemas, visited)
        if resolved is not None:
            candidates.append(resolved)
    if not candidates:
        return None
    candidates.sort(key=lambda seg_id: (segments[seg_id][0], segments[seg_id][1]))
    return candidates[0]


def find_turn_speaker(start, end, turns):
    for turn_start, turn_end, emitter in turns:
        if turn_start <= start and end <= turn_end:
            return emitter
    for turn_start, turn_end, emitter in turns:
        if not (end < turn_start or start > turn_end):
            return emitter
    return "Unknown"


def parse_stac_pair(game_id, aa_bytes, ac_text):
    root = ET.fromstring(aa_bytes)
    segments = {}
    turns = []
    dialogues = []

    for unit in root.findall("unit"):
        uid = unit.attrib["id"]
        utype = unit.findtext("characterisation/type")
        start_el = unit.find("positioning/start/singlePosition")
        end_el = unit.find("positioning/end/singlePosition")
        if start_el is None or end_el is None:
            continue
        start = int(start_el.attrib["index"])
        end = int(end_el.attrib["index"])
        if utype == "Segment":
            segments[uid] = (start, end, ac_text[start:end].strip())
        elif utype == "Turn":
            emitter = ""
            for feat in unit.findall("characterisation/featureSet/feature"):
                if feat.attrib.get("name") == "Emitter" and feat.text:
                    emitter = feat.text.strip()
            turns.append((start, end, emitter or "Unknown"))
        elif utype == "Dialogue":
            dialogues.append((start, end, uid))

    schemas = {}
    for schema in root.findall("schema"):
        pos = schema.find("positioning")
        members = []
        if pos is not None:
            for child in pos:
                if child.tag in ("embedded-unit", "embedded-schema"):
                    members.append(child.attrib["id"])
        schemas[schema.attrib["id"]] = members

    dialogues.sort(key=lambda item: (item[0], item[1]))
    turns.sort(key=lambda item: (item[0], item[1]))

    seg_to_dlg = {}
    dlg_objs = []
    for dlg_start, dlg_end, dlg_uid in dialogues:
        dlg_segs = [
            (uid, start, end, txt)
            for uid, (start, end, txt) in segments.items()
            if dlg_start <= start and end <= dlg_end
        ]
        dlg_segs.sort(key=lambda item: (item[1], item[2]))
        edus = []
        for idx, (uid, start, end, txt) in enumerate(dlg_segs):
            speaker = find_turn_speaker(start, end, turns)
            edus.append({"speaker": speaker, "text": txt})
            seg_to_dlg[uid] = (len(dlg_objs), idx)
        dlg_objs.append({"id": f"{game_id}:{dlg_uid}", "game": game_id, "edus": edus, "relations": []})

    for rel in root.findall("relation"):
        rtype = rel.findtext("characterisation/type")
        if rtype not in REL_TO_ID:
            continue
        terms = [term.attrib["id"] for term in rel.findall("positioning/term")]
        if len(terms) != 2:
            continue
        src_seg = resolve_schema_head(terms[0], segments, schemas)
        tgt_seg = resolve_schema_head(terms[1], segments, schemas)
        if src_seg not in seg_to_dlg or tgt_seg not in seg_to_dlg:
            continue
        dlg_idx1, pos1 = seg_to_dlg[src_seg]
        dlg_idx2, pos2 = seg_to_dlg[tgt_seg]
        if dlg_idx1 != dlg_idx2 or pos1 == pos2:
            continue
        src_pos, tgt_pos = (pos1, pos2) if pos1 < pos2 else (pos2, pos1)
        dlg_objs[dlg_idx1]["relations"].append({"x": src_pos, "y": tgt_pos, "type": rtype})

    return [item for item in dlg_objs if len(item["edus"]) >= 2]


# Convert STAC GOLD annotations into game-level train & test JSON splits
def run_convert_stac(args):
    all_dialogues = []
    for game_id, aa_bytes, ac_text in iter_stac_gold_pairs(args.stac_path):
        all_dialogues.extend(parse_stac_pair(game_id, aa_bytes, ac_text))

    if not all_dialogues:
        raise RuntimeError(f"No STAC GOLD discourse annotations found in {args.stac_path}")

    games = sorted({item["game"] for item in all_dialogues})
    rng = random.Random(args.seed)
    rng.shuffle(games)
    val_game_count = max(1, int(round(len(games) * args.val_ratio)))
    val_games = set(games[:val_game_count])

    train_dialogues = [item for item in all_dialogues if item["game"] not in val_games]
    test_dialogues = [item for item in all_dialogues if item["game"] in val_games]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "stac_train.json").open("w", encoding="utf-8") as f:
        json.dump(train_dialogues, f, ensure_ascii=False)
    with (out_dir / "stac_test.json").open("w", encoding="utf-8") as f:
        json.dump(test_dialogues, f, ensure_ascii=False)

    rel_counts = Counter(rel["type"] for item in all_dialogues for rel in item["relations"])
    print(
        f"converted games={len(games)} dialogues={len(all_dialogues)} "
        f"train={len(train_dialogues)} test={len(test_dialogues)} relations={sum(rel_counts.values())}"
    )
    for name in RELATIONS:
        print(f"  {name}: {rel_counts[name]}")

# Sync format "Speaker: text" btw STAC & Samsum
def format_edu_text(speaker, text):
    clean_spk = (speaker or "Speaker").strip()
    clean_txt = (text or "").strip()
    return f"{clean_spk}: {clean_txt}"


def split_samsum_utterance(line):
    speaker, sep, text = line.partition(":")
    if not sep:
        return "Speaker", line.strip()
    return speaker.strip() or "Speaker", text.strip()


def build_pair_indices(num_edus, max_dist, speakers):
    src_list = []
    dst_list = []
    dist_list = []
    spk_list = []
    for child_pos in range(1, num_edus + 1):
        src_list.append(0)
        dst_list.append(child_pos)
        dist_list.append(0)
        spk_list.append(0)
        min_parent = max(1, child_pos - max_dist)
        for parent_pos in range(min_parent, child_pos):
            src_list.append(parent_pos)
            dst_list.append(child_pos)
            dist_list.append(min(child_pos - parent_pos, max_dist))
            same = 2 if speakers[parent_pos - 1] == speakers[child_pos - 1] else 1
            spk_list.append(same)
    return src_list, dst_list, dist_list, spk_list


def make_parser_class():
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class DiscourseParser(nn.Module):
        def __init__(self, backbone_name, hidden_dim, max_dist, num_relations):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(backbone_name)
            enc_dim = self.encoder.config.hidden_size
            self.hidden_dim = hidden_dim
            self.max_dist = max_dist
            self.ctx_gru = nn.GRU(
                enc_dim,
                hidden_dim // 2,
                num_layers=2,
                bidirectional=True,
                batch_first=True,
                dropout=0.2,
            )
            self.root_vec = nn.Parameter(torch.zeros(1, hidden_dim))
            nn.init.normal_(self.root_vec, std=0.02)
            self.dist_emb = nn.Embedding(max_dist + 1, 32)
            self.spk_emb = nn.Embedding(3, 16)
            pair_dim = hidden_dim * 3 + 48
            self.link_head = nn.Sequential(
                nn.Linear(pair_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, 1),
            )
            self.rel_head = nn.Sequential(
                nn.Linear(pair_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, num_relations),
            )

        def encode_edus(self, input_ids, attention_mask, chunk_size=32):
            pooled = []
            for start in range(0, input_ids.size(0), chunk_size):
                ids_chunk = input_ids[start:start + chunk_size]
                mask_chunk = attention_mask[start:start + chunk_size]
                hidden = self.encoder(input_ids=ids_chunk, attention_mask=mask_chunk).last_hidden_state
                weights = mask_chunk.unsqueeze(-1).float()
                mean_vec = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
                pooled.append(mean_vec)
            return torch.cat(pooled, dim=0)

        def forward(self, input_ids, attention_mask, speakers):
            device = input_ids.device
            edu_vecs = self.encode_edus(input_ids, attention_mask)
            ctx_vecs, _ = self.ctx_gru(edu_vecs.unsqueeze(0))
            ctx_vecs = ctx_vecs.squeeze(0)
            nodes = torch.cat([self.root_vec, ctx_vecs], dim=0)

            num_edus = input_ids.size(0)
            src_list, dst_list, dist_list, spk_list = build_pair_indices(num_edus, self.max_dist, speakers)
            src_idx = torch.tensor(src_list, dtype=torch.long, device=device)
            dst_idx = torch.tensor(dst_list, dtype=torch.long, device=device)
            dist_idx = torch.tensor(dist_list, dtype=torch.long, device=device)
            spk_idx = torch.tensor(spk_list, dtype=torch.long, device=device)

            h_src = nodes[src_idx]
            h_dst = nodes[dst_idx]
            pair_feat = torch.cat(
                [h_src, h_dst, h_src * h_dst, self.dist_emb(dist_idx), self.spk_emb(spk_idx)],
                dim=-1,
            )
            link_scores = self.link_head(pair_feat).squeeze(-1)
            rel_scores = self.rel_head(pair_feat)
            return link_scores, rel_scores, src_list, dst_list

    return DiscourseParser


def decode_dialogue_edges(link_scores, rel_scores, src_list, dst_list, num_edus, min_link_prob):
    import torch

    by_dst = {pos: [] for pos in range(1, num_edus + 1)}
    for pair_idx, (src_pos, dst_pos) in enumerate(zip(src_list, dst_list)):
        by_dst[dst_pos].append((pair_idx, src_pos))

    edges = []
    for child_edu in range(1, num_edus):
        dst_pos = child_edu + 1
        candidates = by_dst[dst_pos]
        pair_indices = [item[0] for item in candidates]
        logits = link_scores[pair_indices]
        probs = torch.softmax(logits, dim=0)
        best_local = int(torch.argmax(probs).item())
        best_pair_idx, best_src_pos = candidates[best_local]
        best_prob = float(probs[best_local].item())
        if best_src_pos > 0 and best_prob >= min_link_prob:
            parent_edu = best_src_pos - 1
            rel_id = int(torch.argmax(rel_scores[best_pair_idx]).item()) + 1
            edges.append((parent_edu, child_edu, rel_id))
    return edges


def compute_f1(pred_set, gold_set):
    if not pred_set and not gold_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not gold_set:
        return 0.0, 0.0, 0.0
    hits = len(pred_set & gold_set)
    prec = hits / len(pred_set)
    rec = hits / len(gold_set)
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate_parser(model, tokenizer, dialogues, max_tok_len, device, min_link_prob):
    import torch

    model.eval()
    gold_links = set()
    pred_links = set()
    gold_rels = set()
    pred_rels = set()

    with torch.no_grad():
        for dlg_idx, item in enumerate(dialogues):
            edus = item["edus"]
            if len(edus) < 2:
                continue
            texts = [format_edu_text(e["speaker"], e["text"]) for e in edus]
            speakers = [e["speaker"] for e in edus]
            enc = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_tok_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            link_scores, rel_scores, src_list, dst_list = model(input_ids, attention_mask, speakers)
            edges = decode_dialogue_edges(
                link_scores.detach().cpu(),
                rel_scores.detach().cpu(),
                src_list,
                dst_list,
                len(edus),
                min_link_prob,
            )
            for parent_edu, child_edu, rel_id in edges:
                pred_links.add((dlg_idx, parent_edu, child_edu))
                pred_rels.add((dlg_idx, parent_edu, child_edu, rel_id))
            for rel in item["relations"]:
                rel_id = REL_TO_ID[rel["type"]]
                gold_links.add((dlg_idx, rel["x"], rel["y"]))
                gold_rels.add((dlg_idx, rel["x"], rel["y"], rel_id))

    link_p, link_r, link_f1 = compute_f1(pred_links, gold_links)
    rel_p, rel_r, rel_f1 = compute_f1(pred_rels, gold_rels)
    return {
        "link_p": round(link_p, 4),
        "link_r": round(link_r, 4),
        "link_f1": round(link_f1, 4),
        "rel_p": round(rel_p, 4),
        "rel_r": round(rel_r, 4),
        "rel_f1": round(rel_f1, 4),
    }


def compute_dialogue_loss(link_scores, rel_scores, src_list, dst_list, num_edus, relations, device):
    import torch
    import torch.nn.functional as F

    pair_lookup = {(src_pos, dst_pos): idx for idx, (src_pos, dst_pos) in enumerate(zip(src_list, dst_list))}
    by_dst = {pos: [] for pos in range(1, num_edus + 1)}
    for pair_idx, (src_pos, dst_pos) in enumerate(zip(src_list, dst_list)):
        by_dst[dst_pos].append((pair_idx, src_pos))

    gold_parents = {}
    gold_triples = []
    for rel in relations:
        src_edu = rel["x"]
        tgt_edu = rel["y"]
        if src_edu >= num_edus or tgt_edu >= num_edus or src_edu >= tgt_edu:
            continue
        rel_idx = REL_TO_ID[rel["type"]] - 1
        gold_triples.append((src_edu + 1, tgt_edu + 1, rel_idx))
        prev = gold_parents.get(tgt_edu)
        if prev is None or src_edu > prev:
            gold_parents[tgt_edu] = src_edu

    link_losses = []
    for child_edu in range(1, num_edus):
        dst_pos = child_edu + 1
        candidates = by_dst[dst_pos]
        target_src = gold_parents[child_edu] + 1 if child_edu in gold_parents else 0
        target_local = None
        for local_idx, (_, src_pos) in enumerate(candidates):
            if src_pos == target_src:
                target_local = local_idx
                break
        if target_local is None:
            continue
        pair_indices = [item[0] for item in candidates]
        logits = link_scores[pair_indices].unsqueeze(0)
        target_tensor = torch.tensor([target_local], dtype=torch.long, device=device)
        link_losses.append(F.cross_entropy(logits, target_tensor))

    rel_indices = []
    rel_targets = []
    for src_pos, dst_pos, rel_idx in gold_triples:
        pair_idx = pair_lookup.get((src_pos, dst_pos))
        if pair_idx is not None:
            rel_indices.append(pair_idx)
            rel_targets.append(rel_idx)

    total_loss = torch.tensor(0.0, device=device)
    if link_losses:
        total_loss = total_loss + torch.stack(link_losses).mean()
    if rel_indices:
        rel_idx_tensor = torch.tensor(rel_indices, dtype=torch.long, device=device)
        rel_tgt_tensor = torch.tensor(rel_targets, dtype=torch.long, device=device)
        total_loss = total_loss + F.cross_entropy(rel_scores[rel_idx_tensor], rel_tgt_tensor)
    return total_loss


def run_train_parser(args):
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with Path(args.train_json).open(encoding="utf-8") as f:
        train_data = json.load(f)
    with Path(args.val_json).open(encoding="utf-8") as f:
        val_data = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    parser_cls = make_parser_class()
    model = parser_cls(args.backbone, args.hidden_dim, args.max_dist, len(RELATIONS)).to(device)

    backbone_params = list(model.encoder.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )

    steps_per_epoch = max(1, (len(train_data) + args.grad_accum - 1) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_rel_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_data)))
        random.shuffle(order)
        optimizer.zero_grad()
        running_loss = 0.0
        step_count = 0

        for step_idx, dlg_idx in enumerate(tqdm(order, desc=f"epoch {epoch}"), start=1):
            item = train_data[dlg_idx]
            edus = item["edus"][:args.max_train_edus]
            if len(edus) < 2:
                continue
            texts = [format_edu_text(e["speaker"], e["text"]) for e in edus]
            speakers = [e["speaker"] for e in edus]
            enc = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=args.max_tok_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            amp_ctx = torch.cuda.amp.autocast(enabled=use_amp) if use_amp else nullcontext()
            with amp_ctx:
                link_scores, rel_scores, src_list, dst_list = model(input_ids, attention_mask, speakers)
                loss = compute_dialogue_loss(
                    link_scores,
                    rel_scores,
                    src_list,
                    dst_list,
                    len(edus),
                    item["relations"],
                    device,
                )
                scaled_loss = loss / args.grad_accum

            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item())
            step_count += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(order):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        metrics = evaluate_parser(model, tokenizer, val_data, args.max_tok_len, device, args.min_link_prob)
        avg_loss = running_loss / max(1, step_count)
        print(
            f"epoch={epoch} train_loss={avg_loss:.4f} "
            f"val_link_f1={metrics['link_f1']:.4f} val_rel_f1={metrics['rel_f1']:.4f}"
        )
        if metrics["rel_f1"] > best_rel_f1:
            best_rel_f1 = metrics["rel_f1"]
            payload = {
                "state_dict": model.state_dict(),
                "backbone": args.backbone,
                "hidden_dim": args.hidden_dim,
                "max_dist": args.max_dist,
                "max_tok_len": args.max_tok_len,
                "relations": RELATIONS,
                "val_metrics": metrics,
            }
            torch.save(payload, out_dir / "parser.pt")
            with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
            print("saved best parser.pt rel_f1=", best_rel_f1)


def build_relation_matrix(num_utts, matrix_size, edges, directed):
    adj = [[0] * matrix_size for _ in range(matrix_size)]
    for idx in range(num_utts):
        adj[idx][idx] = SELF_LOOP_ID
    for src_edu, tgt_edu, rel_id in edges:
        if 0 <= src_edu < num_utts and 0 <= tgt_edu < num_utts and src_edu != tgt_edu:
            adj[src_edu][tgt_edu] = rel_id
            if not directed:
                adj[tgt_edu][src_edu] = rel_id
    return adj

# Predict discourse graphs & Save adj pickles (.pkl)
def run_predict_samsum(args):
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    tokenizer = AutoTokenizer.from_pretrained(ckpt["backbone"])
    parser_cls = make_parser_class()
    model = parser_cls(
        ckpt["backbone"],
        ckpt["hidden_dim"],
        ckpt["max_dist"],
        len(ckpt["relations"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == "cuda"

    for split in args.splits:
        src_lines = (data_dir / f"{split}.source").read_text(encoding="utf-8").splitlines()
        parsed_convs = [[split_samsum_utterance(part) for part in line.split(SEP)] for line in src_lines]
        matrix_size = max(len(conv) for conv in parsed_convs)

        adj_list = []
        edge_counts = []
        rel_counter = Counter()
        with torch.no_grad():
            for conv in tqdm(parsed_convs, desc=f"predict {split}"):
                num_utts = len(conv)
                if num_utts < 2:
                    edges = []
                else:
                    texts = [format_edu_text(spk, txt) for spk, txt in conv]
                    speakers = [spk for spk, _ in conv]
                    enc = tokenizer(
                        texts,
                        padding=True,
                        truncation=True,
                        max_length=ckpt["max_tok_len"],
                        return_tensors="pt",
                    )
                    input_ids = enc["input_ids"].to(device)
                    attention_mask = enc["attention_mask"].to(device)
                    amp_ctx = torch.cuda.amp.autocast(enabled=use_amp) if use_amp else nullcontext()
                    with amp_ctx:
                        link_scores, rel_scores, src_list, dst_list = model(input_ids, attention_mask, speakers)
                    edges = decode_dialogue_edges(
                        link_scores.detach().cpu(),
                        rel_scores.detach().cpu(),
                        src_list,
                        dst_list,
                        num_utts,
                        args.min_link_prob,
                    )
                for _, _, rel_id in edges:
                    rel_counter[RELATIONS[rel_id - 1]] += 1
                edge_counts.append(len(edges))
                adj_list.append(build_relation_matrix(num_utts, matrix_size, edges, args.directed))

        out_path = out_dir / f"{split}_relation_adj.pkl"
        with out_path.open("wb") as f:
            pickle.dump(adj_list, f, protocol=4)

        avg_utts = sum(len(conv) for conv in parsed_convs) / max(1, len(parsed_convs))
        avg_edges = sum(edge_counts) / max(1, len(edge_counts))
        total_edges = sum(rel_counter.values())
        print(
            f"split={split} count={len(adj_list)} matrix_size={matrix_size} "
            f"avg_utts={avg_utts:.2f} avg_edges={avg_edges:.2f} total_edges={total_edges}"
        )
        for name, count in rel_counter.most_common():
            pct = 100.0 * count / max(1, total_edges)
            print(f"  {name}: {count} ({pct:.1f}%)")


def infer_heuristic_relation(prev_spk, prev_txt, cur_spk, cur_txt):
    low_cur = cur_txt.lower()
    low_prev = prev_txt.lower()
    if "?" in low_prev and prev_spk != cur_spk:
        return REL_TO_ID["Question-answer_pair"]
    if "?" in low_cur:
        return REL_TO_ID["Clarification_question"]
    if prev_spk == cur_spk:
        return REL_TO_ID["Continuation"]
    if any(low_cur.startswith(tok) for tok in ("ok", "okay", "sure", "thanks", "thank", "yes", "yeah", "yep", "no", "nope", "great", "cool")):
        return REL_TO_ID["Acknowledgement"]
    if any(tok in low_cur for tok in ("because", "since", "reason")):
        return REL_TO_ID["Explanation"]
    if any(tok in low_cur for tok in ("so ", "therefore", "then ")):
        return REL_TO_ID["Result"]
    if any(tok in low_cur for tok in ("but ", "however", "actually", "instead")):
        return REL_TO_ID["Contrast"]
    return REL_TO_ID["Comment"]


def run_heuristic(args):
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        src_lines = (data_dir / f"{split}.source").read_text(encoding="utf-8").splitlines()
        parsed_convs = [[split_samsum_utterance(part) for part in line.split(SEP)] for line in src_lines]
        matrix_size = max(len(conv) for conv in parsed_convs)
        adj_list = []
        for conv in parsed_convs:
            edges = []
            for idx in range(1, len(conv)):
                prev_spk, prev_txt = conv[idx - 1]
                cur_spk, cur_txt = conv[idx]
                rel_id = infer_heuristic_relation(prev_spk, prev_txt, cur_spk, cur_txt)
                edges.append((idx - 1, idx, rel_id))
            adj_list.append(build_relation_matrix(len(conv), matrix_size, edges, args.directed))
        with (out_dir / f"{split}_relation_adj.pkl").open("wb") as f:
            pickle.dump(adj_list, f, protocol=4)
        print(f"heuristic split={split} count={len(adj_list)} matrix_size={matrix_size}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    conv_cmd = sub.add_parser("convert-stac")
    conv_cmd.add_argument("--stac_path", required=True)
    conv_cmd.add_argument("--out_dir", default="stac_json")
    conv_cmd.add_argument("--val_ratio", type=float, default=0.1)
    conv_cmd.add_argument("--seed", type=int, default=42)
    conv_cmd.set_defaults(func=run_convert_stac)

    train_cmd = sub.add_parser("train-parser")
    train_cmd.add_argument("--train_json", required=True)
    train_cmd.add_argument("--val_json", required=True)
    train_cmd.add_argument("--out_dir", default="discourse_parser_ckpt")
    train_cmd.add_argument("--backbone", default="roberta-base")
    train_cmd.add_argument("--epochs", type=int, default=10)
    train_cmd.add_argument("--lr", type=float, default=3e-5)
    train_cmd.add_argument("--head_lr", type=float, default=5e-4)
    train_cmd.add_argument("--hidden_dim", type=int, default=512)
    train_cmd.add_argument("--max_dist", type=int, default=16)
    train_cmd.add_argument("--max_train_edus", type=int, default=64)
    train_cmd.add_argument("--max_tok_len", type=int, default=64)
    train_cmd.add_argument("--grad_accum", type=int, default=4)
    train_cmd.add_argument("--min_link_prob", type=float, default=0.0)
    train_cmd.add_argument("--seed", type=int, default=42)
    train_cmd.set_defaults(func=run_train_parser)

    pred_cmd = sub.add_parser("predict-samsum")
    pred_cmd.add_argument("--ckpt", required=True)
    pred_cmd.add_argument("--data_dir", default="sbart/data")
    pred_cmd.add_argument("--out_dir", default="sbart/data")
    pred_cmd.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    pred_cmd.add_argument("--min_link_prob", type=float, default=0.0)
    pred_cmd.add_argument("--directed", action="store_true")
    pred_cmd.set_defaults(func=run_predict_samsum)

    heur_cmd = sub.add_parser("heuristic")
    heur_cmd.add_argument("--data_dir", default="sbart/data")
    heur_cmd.add_argument("--out_dir", default="sbart/data")
    heur_cmd.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    heur_cmd.add_argument("--directed", action="store_true")
    heur_cmd.set_defaults(func=run_heuristic)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
