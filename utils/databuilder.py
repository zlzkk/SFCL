import os, json, pickle
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from pytorch_transformers import BertTokenizer, RobertaTokenizer
class InputFeatures(object):
    def __init__(self, input_ids, visual_ids, acoustic_ids, pos_ids, senti_ids, polarity_ids,
                 visual, acoustic, input_mask, segment_ids, label_id):
        self.input_ids = input_ids
        self.visual_ids = visual_ids
        self.acoustic_ids = acoustic_ids
        self.pos_ids = pos_ids
        self.senti_ids = senti_ids
        self.polarity_ids = polarity_ids
        self.visual = visual
        self.acoustic = acoustic
        self.input_mask = input_mask
        self.segment_ids = segment_ids
        self.label_id = label_id
class MultimodalConfig(object):
    def __init__(self, beta_shift, dropout_prob):
        self.beta_shift = beta_shift
        self.dropout_prob = dropout_prob
def _detect_model_type(model_dir: str) -> str:
    cfg = os.path.join(model_dir, "config.json")
    if os.path.isfile(cfg):
        try:
            mt = json.load(open(cfg, encoding="utf-8")).get("model_type", "").lower()
            if mt: return mt
        except Exception:
            pass
    if os.path.isfile(os.path.join(model_dir, "vocab.txt")):
        return "bert"
    return "roberta"
def get_tokenizer(args):
    model_dir = args.model_name_or_path
    mt = _detect_model_type(model_dir)
    if mt in ("bert", "albert"):
        return BertTokenizer.from_pretrained(model_dir, do_lower_case=False)
    else:
        return RobertaTokenizer.from_pretrained(model_dir, do_lower_case=False)
def _is_roberta_tokenizer(tokenizer) -> bool:
    return isinstance(tokenizer, RobertaTokenizer) or "roberta" in tokenizer.__class__.__name__.lower()
def convert_to_features(args, examples, max_seq_length, tokenizer):
    features = []
    is_roberta = _is_roberta_tokenizer(tokenizer)
    special_budget = 3 if is_roberta else 2
    for (ex_index, example) in enumerate(examples):
        (words, visual, acoustic, pos_ids, senti_ids, visual_ids, acoustic_ids), label_id, segment = example
        tokens, inversions = [], []
        for idx, word in enumerate(words):
            sub = tokenizer.tokenize(word)
            tokens.extend(sub)
            inversions.extend([idx] * len(sub))
        assert len(tokens) == len(inversions)
        aligned_pos_ids, aligned_senti_ids = [], []
        prev_word = -1
        for inv_idx in inversions:
            if inv_idx != prev_word:
                aligned_pos_ids.append(pos_ids[inv_idx])
                aligned_senti_ids.append(senti_ids[inv_idx])
                prev_word = inv_idx
            else:
                aligned_pos_ids.append(4)
                aligned_senti_ids.append(1)
        if len(tokens) > max_seq_length - special_budget:
            keep = max_seq_length - special_budget
            tokens = tokens[:keep]
            aligned_pos_ids = aligned_pos_ids[:keep]
            aligned_senti_ids = aligned_senti_ids[:keep]
        visual = np.array(visual)
        visual_ids = np.array(visual_ids)
        acoustic = np.array(acoustic)
        acoustic_ids = np.array(acoustic_ids)
        input_ids, pos_out, senti_out, input_mask, segment_ids, polarity_ids = \
            prepare_sentilare_input(args, tokens, aligned_pos_ids, aligned_senti_ids, tokenizer, is_roberta)
        assert len(input_ids) == args.max_seq_length
        assert len(input_mask) == args.max_seq_length
        assert len(segment_ids) == args.max_seq_length
        assert len(pos_out) == args.max_seq_length
        assert len(senti_out) == args.max_seq_length
        features.append(
            InputFeatures(
                input_ids=input_ids,
                visual_ids=visual_ids,
                acoustic_ids=acoustic_ids,
                pos_ids=pos_out,
                senti_ids=senti_out,
                polarity_ids=polarity_ids,
                input_mask=input_mask,
                segment_ids=segment_ids,
                visual=visual,
                acoustic=acoustic,
                label_id=label_id,
            )
        )
    return features
def prepare_sentilare_input(args, tokens, pos_ids, senti_ids, tokenizer, is_roberta: bool):
    CLS = getattr(tokenizer, "cls_token", "<s>")
    SEP = getattr(tokenizer, "sep_token", "</s>")
    if is_roberta:
        tokens = [CLS] + tokens + [SEP, SEP]
        pos_ids = [4] + pos_ids + [4, 4]
        senti_ids = [1] + senti_ids + [1, 1]
    else:
        tokens = [CLS] + tokens + [SEP]
        pos_ids = [4] + pos_ids + [4]
        senti_ids = [1] + senti_ids + [1]
    input_ids = tokenizer.convert_tokens_to_ids(tokens)
    segment_ids = [0] * len(input_ids)
    input_mask = [1] * len(input_ids)
    pad_length = args.max_seq_length - len(input_ids)
    if pad_length < 0:
        input_ids = input_ids[:args.max_seq_length]
        pos_ids = pos_ids[:args.max_seq_length]
        senti_ids = senti_ids[:args.max_seq_length]
        segment_ids = segment_ids[:args.max_seq_length]
        input_mask = input_mask[:args.max_seq_length]
        pad_length = 0
    if pad_length:
        input_ids += [0] * pad_length
        pos_ids   += [4] * pad_length
        senti_ids += [1] * pad_length
        segment_ids += [0] * pad_length
        input_mask  += [0] * pad_length
    polarity_ids = [5] * args.max_seq_length
    return input_ids, pos_ids, senti_ids, input_mask, segment_ids, polarity_ids
def get_appropriate_dataset(args, data):
    tokenizer = get_tokenizer(args)
    features = convert_to_features(args, data, args.max_seq_length, tokenizer)
    all_input_ids = torch.tensor([f.input_ids for f in features], dtype=torch.long)
    all_visual_ids = torch.tensor([f.visual_ids for f in features], dtype=torch.long)
    all_acoustic_ids = torch.tensor([f.acoustic_ids for f in features], dtype=torch.long)
    all_pos_ids = torch.tensor([f.pos_ids for f in features], dtype=torch.long)
    all_senti_ids = torch.tensor([f.senti_ids for f in features], dtype=torch.long)
    all_polarity_ids = torch.tensor([f.polarity_ids for f in features], dtype=torch.long)
    all_input_mask = torch.tensor([f.input_mask for f in features], dtype=torch.long)
    all_segment_ids = torch.tensor([f.segment_ids for f in features], dtype=torch.long)
    all_visual = torch.tensor([f.visual for f in features], dtype=torch.float)
    all_acoustic = torch.tensor([f.acoustic for f in features], dtype=torch.float)
    all_label_ids = torch.tensor([f.label_id for f in features], dtype=torch.float)
    dataset = TensorDataset(
        all_input_ids,
        all_visual_ids,
        all_acoustic_ids,
        all_pos_ids,
        all_senti_ids,
        all_polarity_ids,
        all_visual,
        all_acoustic,
        all_input_mask,
        all_segment_ids,
        all_label_ids,
    )
    return dataset


def load_datasets(args):
    with open(args.data_path, "rb") as handle:
        data = pickle.load(handle)
    train_data = data["train"]
    dev_data = data["dev"]
    test_data = data["test"]
    train_dataset = get_appropriate_dataset(args, train_data)
    dev_dataset = get_appropriate_dataset(args, dev_data)
    test_dataset = get_appropriate_dataset(args, test_data)
    return train_dataset, dev_dataset, test_dataset


def set_up_data_loader(args, datasets=None):
    train_dataset, dev_dataset, test_dataset = load_datasets(args) if datasets is None else datasets
    num_train_optimization_steps = (
        int(len(train_dataset) / args.train_batch_size / args.gradient_accumulation_step)
        * args.n_epochs
    )
    train_dataloader = DataLoader(
        train_dataset, batch_size=args.train_batch_size, shuffle=True, drop_last=True
    )
    dev_dataloader = DataLoader(
        dev_dataset, batch_size=args.dev_batch_size, shuffle=True
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=args.test_batch_size, shuffle=True
    )
    return (
        train_dataloader,
        dev_dataloader,
        test_dataloader,
        num_train_optimization_steps,
    )
def build_side_loader_from_original_pkl(args):
    import pickle, torch
    from torch.utils.data import Dataset, DataLoader
    class _SideAVDataset(Dataset):
        def __init__(self, split_dict):
            import numpy as np
            self.audio = split_dict["audio"].astype("float32")
            self.vision = split_dict["vision"].astype("float32")
            self.a_len = split_dict["audio_lengths"].astype("int64")
            self.v_len = split_dict["vision_lengths"].astype("int64")
            self.N, _, self.Da = self.audio.shape
            _, _, self.Dv = self.vision.shape
        def __len__(self): return self.N
        def __getitem__(self, i):
            import torch
            a = torch.from_numpy(self.audio[i, :self.a_len[i]])
            v = torch.from_numpy(self.vision[i, :self.v_len[i]])
            return {
                "audio": a, "vision": v,
                "a_len": torch.tensor(self.a_len[i]),
                "v_len": torch.tensor(self.v_len[i]),
                "idx": i,
            }
        @staticmethod
        def collate(batch):
            from torch.nn.utils.rnn import pad_sequence
            A = pad_sequence([b["audio"] for b in batch], batch_first=True)
            V = pad_sequence([b["vision"] for b in batch], batch_first=True)
            a_len = torch.stack([b["a_len"] for b in batch])
            v_len = torch.stack([b["v_len"] for b in batch])
            idx = torch.tensor([b["idx"] for b in batch])
            return {"audio":A,"vision":V,"a_len":a_len,"v_len":v_len,"idx":idx}
    with open(args.data_path, "rb") as f:
        all_splits = pickle.load(f)
    def _make(split_name, bs):
        ds = _SideAVDataset(all_splits[split_name])
        return DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=_SideAVDataset.collate), ds.Da, ds.Dv
    side_train, Da, Dv = _make("train", args.train_batch_size)
    side_valid, _, _  = _make("valid" if "valid" in all_splits else "dev", args.dev_batch_size)
    side_test,  _, _  = _make("test",  args.test_batch_size)
    return (side_train, side_valid, side_test), (Da, Dv)
