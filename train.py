import argparse
import json
import os
import random
import time
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import MSELoss
from torch.utils.data import DataLoader
from pytorch_transformers import AdamW

from utils.databuilder import load_datasets, set_up_data_loader
from utils.metric import score_model
from utils.set_seed import set_random_seed

DEVICE = torch.device("cuda:0")
PRESETS = {
    "mosi": (1517, 64, 7e-5, 0.0, "unaligned_504.pkl", "sentilare_roberta"),
    "mosei": (179, 128, 2e-5, 0.01, "MOunaligned_504mo.pkl", "sentilare_roberta"),
    "sims": (1738, 64, 4e-5, 0.0, "unaligned_3921.pkl", "sentilare_bert"),
}


SEARCH_SPACE = {
    "learning_rate": (1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 6e-5, 7e-5, 8e-5, 9e-5),
    "train_batch_size": (32, 64, 96, 128),
    "dropout": (0.1, 0.2),
    "field_context_scale": (0.4, 0.5, 0.6),
    "field_prior_scale": (0.4, 0.5, 0.6),
    "field_margin": (0.2, 0.3, 0.4),
    "field_neutral_w": (0.05, 0.08, 0.1),
    "field_label_temp": (0.5, 1.0, 2.0, 3.0),
    "field_sep_w": (0.03, 0.05, 0.1),
    "field_token_w": (0.05, 0.1),
    "field_sentence_w": (0.05, 0.1, 0.2),
}


def configurations(args):
    if args.search is None:
        yield args
        return

    names = args.search or list(SEARCH_SPACE)
    for values in product(*(SEARCH_SPACE[name] for name in names)):
        trial = argparse.Namespace(**vars(args))
        for name, value in zip(names, values):
            setattr(trial, name, value)
        yield trial


def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=PRESETS, default="mosi")
    parser.add_argument("--data_path")
    parser.add_argument("--model_name_or_path")
    parser.add_argument("--search", nargs="*", choices=tuple(SEARCH_SPACE), metavar="PARAM",
                        help="Grid search over the named parameters, or the full grid if none are named")
    parser.add_argument("--save_model", metavar="PATH", help="Save the validation-selected checkpoint")
    parser.add_argument("--train_batch_size", type=int)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--max_seq_length", type=int, default=60)
    parser.add_argument("--dev_batch_size", type=int, default=128)
    parser.add_argument("--test_batch_size", type=int, default=128)
    parser.add_argument("--gradient_accumulation_step", type=int, default=1)
    parser.add_argument("--n_epochs", type=int, default=15)
    parser.add_argument("--warmup_proportion", type=float, default=0.10)
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--field_context_scale", type=float, default=0.4)
    parser.add_argument("--field_prior_scale", type=float, default=0.6)
    parser.add_argument("--field_margin", type=float, default=0.2)
    parser.add_argument("--field_label_temp", type=float, default=3.0)
    parser.add_argument("--field_neutral_w", type=float, default=0.08)
    parser.add_argument("--field_sep_w", type=float, default=0.03)
    parser.add_argument("--field_token_w", type=float, default=0.05)
    parser.add_argument("--field_sentence_w", type=float, default=0.10)
    parser.add_argument("--use_wandb", action="store_true")
    args = parser.parse_args()
    if args.search and len(set(args.search)) != len(args.search):
        parser.error("Each search parameter must be specified only once")
    _, batch, lr, wd, data, encoder = PRESETS[args.dataset]
    for name, value in {
        "train_batch_size": batch,
        "learning_rate": lr,
        "weight_decay": wd,
        "data_path": f"./dataset/{data}",
        "model_name_or_path": f"./pretrained_model/{encoder}",
    }.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    args.head_xattn_layers = 2
    args.head_xattn_heads = 4
    args.head_ffn_mult = 4
    args.head_use_ot = True
    args.head_ot_eps = 0.12
    args.head_ot_iters = 8
    args.head_ot_tau = 0.5
    args.head_msd = 14
    args.field_charge_temp = 1.0
    return args


def tqdm(iterable, **kwargs):
    return iterable


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def scale(step):
        if step < num_warmup_steps:
            return step / max(1, num_warmup_steps)
        return max(0.0, (num_training_steps - step) / max(1, num_training_steps - num_warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)



def _detect_model_type(model_dir: str) -> str:
    cfg = os.path.join(model_dir, "config.json")
    if os.path.isfile(cfg):
        try:
            return json.load(open(cfg, encoding="utf-8")).get("model_type", "").lower()
        except Exception:
            pass
    return "bert" if os.path.isfile(os.path.join(model_dir, "vocab.txt")) else "roberta"

def _resolve_model_dir(path, fallback):
    model_dir = os.path.expanduser(path or fallback)
    for name in ("config.json", "pytorch_model.bin"):
        if not os.path.isfile(os.path.join(model_dir, name)):
            raise FileNotFoundError(f"Missing {name} in {model_dir}")
    return model_dir

def prep_for_training(args, num_train_optimization_steps: int):
    # 鈽?鍏堟妸璺緞绾犳涓虹湡姝ｇ殑妯″瀷鐩綍
    model_dir = _resolve_model_dir(args.model_name_or_path, fallback="./pretrained_model/sentilare_roberta")
    print(f"[Model] using directory = {model_dir}")

    mt = _detect_model_type(model_dir)
    print(f"[Model] detected model_type = {mt}")

    if mt in ("bert", "albert"):
        from networks.SentiLARE.modeling_sentilr import BertForSequenceClassification
        from pytorch_transformers import BertConfig  # 纭繚鏈夎繖涓鍏?
        config = BertConfig.from_pretrained(model_dir, num_labels=1, finetuning_task='sst')

        # <<< 鍐欒繘 config锛氬垎绫诲ご鐨勫彲閰嶇疆椤?>>>
        config.head_xattn_layers = int(args.head_xattn_layers)
        config.head_xattn_heads  = int(args.head_xattn_heads)
        config.head_ffn_mult     = int(args.head_ffn_mult)
        config.head_use_ot       = bool(args.head_use_ot)
        config.head_ot_eps       = float(args.head_ot_eps)
        config.head_ot_iters     = int(args.head_ot_iters)
        config.head_ot_tau       = float(args.head_ot_tau)
        config.head_msd          = int(args.head_msd)
        config.field_prior_scale = float(args.field_prior_scale)
        config.field_context_scale = float(args.field_context_scale)
        config.field_charge_temp = float(args.field_charge_temp)
        config.hidden_dropout_prob = args.dropout
        config.field_sep_w = args.field_sep_w
        config.field_token_w = float(args.field_token_w)
        config.field_sentence_w = float(args.field_sentence_w)
        config.field_neutral_w = float(args.field_neutral_w)
        config.field_margin = float(args.field_margin)
        config.field_label_temp = float(args.field_label_temp)

        model = BertForSequenceClassification.from_pretrained(
            model_dir,
            config=config,
            pos_tag_embedding=True, senti_embedding=True, polarity_embedding=True
        )
        backbone = model.bert

    else:
        from networks.SentiLARE.modeling_sentilr_roberta import RobertaForSequenceClassification
        from pytorch_transformers import RobertaConfig  # 纭繚鏈夎繖涓鍏?
        config = RobertaConfig.from_pretrained(model_dir, num_labels=1, finetuning_task='sst')

        # <<< 鍐欒繘 config锛氬垎绫诲ご鐨勫彲閰嶇疆椤?>>>
        config.head_xattn_layers = int(args.head_xattn_layers)
        config.head_xattn_heads  = int(args.head_xattn_heads)
        config.head_ffn_mult     = int(args.head_ffn_mult)
        config.head_use_ot       = bool(args.head_use_ot)
        config.head_ot_eps       = float(args.head_ot_eps)
        config.head_ot_iters     = int(args.head_ot_iters)
        config.head_ot_tau       = float(args.head_ot_tau)
        config.head_msd          = int(args.head_msd)
        config.field_prior_scale = float(args.field_prior_scale)
        config.field_context_scale = float(args.field_context_scale)
        config.field_charge_temp = float(args.field_charge_temp)
        config.hidden_dropout_prob = args.dropout
        config.field_sep_w = args.field_sep_w
        config.field_token_w = float(args.field_token_w)
        config.field_sentence_w = float(args.field_sentence_w)
        config.field_neutral_w = float(args.field_neutral_w)
        config.field_margin = float(args.field_margin)
        config.field_label_temp = float(args.field_label_temp)

        model = RobertaForSequenceClassification.from_pretrained(
            model_dir,
            config=config,
            pos_tag_embedding=True, senti_embedding=True, polarity_embedding=True
        )
        backbone = model.roberta

    if hasattr(model, "classifier") and hasattr(model.classifier, "vis_auto_save"):
        model.classifier.vis_auto_save = False

    model.to(DEVICE)
    # optimizer 鍒嗙粍锛堢粰 CE 鍗曠嫭 lr锛?
    param_optimizer = list(model.named_parameters())
    no_decay = ["bias", "LayerNorm.weight"]

    ce_module = getattr(backbone, "encoder").CE if hasattr(getattr(backbone, "encoder"), "CE") else None
    ce_params = list(ce_module.parameters()) if ce_module is not None else []
    ce_ids = {id(p) for p in ce_params}

    base_params_wd  = [p for n, p in param_optimizer if id(p) not in ce_ids and not any(nd in n for nd in no_decay)]
    base_params_nwd = [p for n, p in param_optimizer if id(p) not in ce_ids and     any(nd in n for nd in no_decay)]

    optimizer_grouped_parameters = [
        {"params": base_params_wd,  "weight_decay": args.weight_decay},
        {"params": ce_params,       "lr": args.learning_rate, "weight_decay": args.weight_decay},
        {"params": base_params_nwd, "weight_decay": 0.0},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_proportion * num_train_optimization_steps),
        num_training_steps=int(num_train_optimization_steps),
    )
    return model, optimizer, scheduler

def train_epoch(args, model: nn.Module, train_dataloader: DataLoader, optimizer, scheduler):
    model.train()
    preds, labels = [], []
    tr_loss, nb_tr_steps = 0.0, 0
    total_train_time = 0.0
    total_samples = 0

    for step, batch in enumerate(tqdm(train_dataloader, desc="Iteration")):
        batch = tuple(t.to(DEVICE) for t in batch)
        input_ids, v_ids, a_ids, pos_ids, senti_ids, polarity_ids, visual, acoustic, input_mask, segment_ids, label_ids = batch
        visual = torch.squeeze(visual, 1)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        outputs = model(
            input_ids, visual, acoustic, v_ids, a_ids,
            pos_ids, senti_ids, polarity_ids,
            attention_mask=input_mask,
            token_type_ids=segment_ids,
            labels=label_ids,
        )
        loss = outputs[0]
        logits = outputs[1]

        if args.gradient_accumulation_step > 1:
            loss = loss / args.gradient_accumulation_step

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        tr_loss += float(loss.item())
        nb_tr_steps += 1

        if (step + 1) % args.gradient_accumulation_step == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_train_time += (time.perf_counter() - t0)
        total_samples += int(label_ids.size(0))

        preds.extend(np.squeeze(logits.detach().cpu().numpy()).tolist())
        labels.extend(np.squeeze(label_ids.detach().cpu().numpy()).tolist())

    train_stats = {
        "total_train_time_s": total_train_time,
        "train_ips": total_samples / max(total_train_time, 1e-12),
        "num_train_samples": total_samples,
    }
    return tr_loss / max(1, nb_tr_steps), np.array(preds), np.array(labels), train_stats

def evaluate_epoch(args, model: nn.Module, dataloader: DataLoader):
    model.eval()
    preds, labels = [], []
    total_loss, nb_steps = 0.0, 0
    total_infer_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for step, batch in enumerate(dataloader):
            batch = tuple(t.to(DEVICE) for t in batch)
            input_ids, v_ids, a_ids, pos_ids, senti_ids, polarity_ids, visual, acoustic, input_mask, segment_ids, label_ids = batch
            visual = torch.squeeze(visual, 1)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            logits = model(
                input_ids, visual, acoustic, v_ids, a_ids,
                pos_ids, senti_ids, polarity_ids,
                token_type_ids=segment_ids,
                attention_mask=input_mask,
                labels=None,
            )[0]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_infer_time += (time.perf_counter() - t0)
            total_samples += int(label_ids.size(0))

            loss = MSELoss()(logits.view(-1), label_ids.view(-1))
            if args.gradient_accumulation_step > 1:
                loss = loss / args.gradient_accumulation_step

            total_loss += float(loss.item()); nb_steps += 1
            preds.extend(np.squeeze(logits.detach().cpu().numpy()).tolist())
            labels.extend(np.squeeze(label_ids.detach().cpu().numpy()).tolist())

    infer_stats = {
        "total_infer_time_s": total_infer_time,
        "test_ips": total_samples / max(total_infer_time, 1e-12),
        "num_eval_samples": total_samples,
    }
    return total_loss / max(1, nb_steps), np.array(preds), np.array(labels), infer_stats

def test_metrics(args, model, test_loader):
    _, predictions, labels, _ = evaluate_epoch(args, model, test_loader)
    acc, mae, corr, f1 = score_model(predictions, labels)
    acc_with_zero, _, _, f1_with_zero = score_model(predictions, labels, use_zero=True)
    return {
        "mae": float(mae),
        "corr": float(corr),
        "acc2_nonneg": 100 * float(acc_with_zero),
        "acc2_nonzero": 100 * float(acc),
        "f1_nonneg": 100 * float(f1_with_zero),
        "f1_nonzero": 100 * float(f1),
    }


def train(args, model, train_loader, valid_loader, test_loader, optimizer, scheduler, best_mae=float("inf")):
    best = None
    weights = None
    for epoch in range(1, args.n_epochs + 1):
        train_loss, _, _, _ = train_epoch(args, model, train_loader, optimizer, scheduler)
        _, valid_predictions, valid_labels, _ = evaluate_epoch(args, model, valid_loader)
        validation_mae = float(np.mean(np.abs(valid_predictions - valid_labels)))
        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "validation_mae": validation_mae,
        }
        if args.search is None:
            python_rng = random.getstate()
            numpy_rng = np.random.get_state()
            try:
                with torch.random.fork_rng():
                    row.update(test_metrics(args, model, test_loader))
            finally:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
        print(json.dumps(row), flush=True)
        if args.use_wandb:
            import wandb
            wandb.log(row)

        if np.isfinite(validation_mae) and (best is None or validation_mae < best["validation_mae"]):
            best = row
            if validation_mae < best_mae and (args.search is not None or args.save_model):
                weights = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        if args.early_stop_patience > 0 and best is not None and epoch - best["epoch"] >= args.early_stop_patience:
            break

    if best is None:
        raise RuntimeError("No finite validation MAE was obtained")
    return dict(best, epochs_run=epoch), weights


def main():
    args = parser_args()
    torch.set_num_threads(1)
    datasets = load_datasets(args)
    best = None
    best_mae = float("inf")
    for trial in configurations(args):
        set_random_seed(PRESETS[trial.dataset][0])
        params = {name: getattr(trial, name) for name in SEARCH_SPACE}
        print("CONFIG", json.dumps(params), flush=True)
        if trial.use_wandb:
            import wandb
            wandb.init(project="SFCL", config=vars(trial))
        train_loader, valid_loader, test_loader, steps = set_up_data_loader(trial, datasets)
        model, optimizer, scheduler = prep_for_training(trial, steps)
        result, weights = train(trial, model, train_loader, valid_loader, test_loader,
                                optimizer, scheduler, best_mae)
        del optimizer, scheduler
        if result["validation_mae"] < best_mae:
            best_mae = result["validation_mae"]
            best = dict(result, dataset=trial.dataset, selection_metric="validation_mae", parameters=params)
            if args.search is not None:
                # Keep the selected configuration as well as its learned weights.
                best_args = trial
                model.zero_grad(set_to_none=True)
                best_model = model.cpu()
                best_model.load_state_dict(weights)
            else:
                best_weights = weights
        if trial.use_wandb:
            wandb.finish()
        del model, weights

    if args.search is not None:
        best_model.to(DEVICE)
        best.update(test_metrics(best_args, best_model, test_loader))
        if args.save_model:
            best_weights = best_model.cpu().state_dict()
    if args.save_model:
        path = Path(args.save_model)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            checkpoint = Path(tmp) / "model.pt"
            torch.save({"model_state_dict": best_weights, **best}, checkpoint)
            os.replace(checkpoint, path)
    print("VALIDATION_MAE_SELECTED_TEST", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
