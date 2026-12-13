import os, sys, time, pickle, shutil, inspect
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from functools import lru_cache
STANZA_RESOURCE_DIR = "./stanza_resources/en"
INPUT_PKL  = "unaligned_50.pkl"
OUTPUT_PKL = "MOunaligned_504mo.pkl"
USE_GPU = True
ALLOW_NLTK_DOWNLOAD = False
MAX_LEN = 50
TOKEN_MAX_LEN = 50
VISUAL_GMM_COMPONENTS = 16
AUDIO_GMM_COMPONENTS = 6
FALLBACK_KMEANS_MAX_ITER = 300
RANDOM_STATE = 42
SEQ_REDUCE = 'mean'
LOG_EVERY = 100
_t0 = time.time()
def log(msg: str):
    dt = time.time() - _t0
    print(f"[{dt:7.2f}s] {msg}", flush=True)
def die(msg: str, code: int = 1):
    log(f"[FATAL] {msg}")
    sys.exit(code)
try:
    import torch
    sig = inspect.signature(torch.load)
    if 'weights_only' not in sig.parameters:
        _orig_load = torch.load
        def _load_compat(*args, **kwargs):
            kwargs.pop('weights_only', None)
            return _orig_load(*args, **kwargs)
        torch.load = _load_compat
        print("[Patch] torch.load ignores the weights_only argument", flush=True)
except Exception:
    pass
import nltk
from nltk.corpus import sentiwordnet as swn, wordnet as wn
try:
    _ = wn.synsets('good')
except LookupError:
    if ALLOW_NLTK_DOWNLOAD:
        log("NLTK wordnet/sentiwordnet not found; downloading resources.")
        nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('sentiwordnet')
    else:
        die("NLTK wordnet/sentiwordnet resources are missing. Place them under nltk_data or set ALLOW_NLTK_DOWNLOAD=True.")
def _to_scalar_str(x) -> str:
    if isinstance(x, bytes):
        try:
            return x.decode('utf-8', errors='ignore')
        except Exception:
            return str(x)
    if isinstance(x, np.generic):
        return str(x.item())
    return str(x)
def normalize_tokens(obj) -> List[str]:
    if isinstance(obj, (list, tuple)):
        return [_to_scalar_str(t) for t in obj]
    elif isinstance(obj, np.ndarray):
        return [_to_scalar_str(x) for x in obj.ravel()]
    else:
        return [_to_scalar_str(obj)]
def simple_tokenize(text: str) -> List[str]:
    return [w for w in str(text).strip().lower().split() if w]
def is_text_token_list(x) -> bool:
    if not isinstance(x, (list, tuple)) or len(x) == 0:
        return False
    sample = x[:min(8, len(x))]
    for t in sample:
        if not isinstance(t, str): return False
        if not any(c.isalpha() for c in t): return False
    return True
def safe_get_words(split_dict, i: int, token_max_len: int = 50) -> List[str]:
    if 'text' in split_dict and split_dict['text'] is not None:
        cand = split_dict['text'][i]
        if is_text_token_list(cand):
            words = [w.strip().lower() for w in cand if isinstance(w, str) and w.strip()]
        else:
            words = simple_tokenize(split_dict['raw_text'][i])
    else:
        words = simple_tokenize(split_dict['raw_text'][i])
    return words[:token_max_len]
def clean_seg_id(seg_id) -> str:
    return str(seg_id).replace('$_$', '_')
def _ensure(src: str, dst: str):
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.symlink(src, dst)
        except Exception:
            shutil.copy2(src, dst)
def prepare_stanza_dir(base_dir: str) -> str:
    base_dir = os.path.normpath(os.path.realpath(os.path.expanduser(base_dir)))
    resource_root = os.path.dirname(base_dir) if os.path.basename(base_dir) == "pos" else base_dir
    log(f"Resource root: {resource_root}")
    need = {
        ("pos","combined_charlm.pt"):      os.path.join(resource_root, "pos", "combined_charlm.pt"),
        ("tokenize","combined.pt"):        os.path.join(resource_root, "tokenize", "combined.pt"),
        ("forward_charlm","1billion.pt"):  os.path.join(resource_root, "forward_charlm", "1billion.pt"),
        ("backward_charlm","1billion.pt"): os.path.join(resource_root, "backward_charlm", "1billion.pt"),
        ("pretrain","conll17.pt"):         os.path.join(resource_root, "pretrain", "conll17.pt"),
    }
    missing = [p for p in need.values() if not os.path.isfile(p)]
    if missing:
        die("Missing required model files:\n  " + "\n  ".join(missing))
    pkg_root = os.path.join(resource_root, "en", "default")
    for d in ["pos","tokenize","mwt","lemma","pretrain","ner",
              "forward_charlm","backward_charlm","sentiment","constituency","depparse"]:
        os.makedirs(os.path.join(pkg_root, d), exist_ok=True)
    for (sub, fname), src in need.items():
        _ensure(src, os.path.join(pkg_root, sub, fname))
        log(f"[OK] {sub}/{fname}: {os.path.join(pkg_root, sub, fname)}")
    lemma_src = os.path.join(resource_root, "lemma", "combined_nocharlm.pt")
    if os.path.isfile(lemma_src):
        _ensure(lemma_src, os.path.join(pkg_root, "lemma", "combined.pt"))
    alias_pairs = [
        ("pos/combined_charlm.pt",      os.path.join(pkg_root, "pos", "combined_charlm.pt")),
        ("tokenize/combined.pt",        os.path.join(pkg_root, "tokenize", "combined.pt")),
        ("forward_charlm/1billion.pt",  os.path.join(pkg_root, "forward_charlm", "1billion.pt")),
        ("backward_charlm/1billion.pt", os.path.join(pkg_root, "backward_charlm", "1billion.pt")),
        ("pretrain/conll17.pt",         os.path.join(pkg_root, "pretrain", "conll17.pt")),
    ]
    for rel, target in alias_pairs:
        alias = os.path.join(resource_root, "en", rel)
        _ensure(target, alias)
    log(f"Offline Stanza directory prepared: {pkg_root}")
    return resource_root
def force_offline_env():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["STANZA_RESOURCES_DEFAULT_VERSION"] = "local"
def build_stanza_pipeline(resource_root: str):
    force_offline_env()
    import stanza
    import stanza.resources.common as rc
    from stanza.pipeline.core import DownloadMethod
    rc.download_models = lambda *a, **k: None
    rc.request_file = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Download is disabled in offline mode"))
    rc.download_file = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Download is disabled in offline mode"))
    processors = "tokenize,pos"
    package = {"tokenize": "default", "pos": "default"}
    log(f"Initializing Stanza pipeline (GPU={USE_GPU}, processors={processors}, package={package})...")
    nlp = stanza.Pipeline(
        lang="en",
        processors=processors,
        package=package,
        dir=resource_root,
        use_gpu=USE_GPU,
        tokenize_pretokenized=True,
        pos_batch_size=256,
        verbose=False,
        download_method=DownloadMethod.NONE
    )
    try:
        log(f"torch.cuda.is_available = {torch.cuda.is_available()}")
    except Exception:
        pass
    log("Stanza pipeline is ready.")
    return nlp
def stanza_pos_tags(nlp, words: List[str]) -> List[str]:
    doc = nlp([words])
    return [w.xpos or w.upos for sent in doc.sentences for w in sent.words][:len(words)]
def pos_tag_ids_from_tag(tag: str) -> int:
    t = tag or ""
    if t.startswith('VB') or t == 'VERB': return 0
    if t.startswith('JJ') or t == 'ADJ':  return 1
    if t.startswith('RB') or t == 'ADV':  return 2
    if t.startswith('NN') or t in ('NOUN','PROPN'): return 3
    return 4
def ptb_to_wn_pos(tag: str):
    t = tag or ""
    if t.startswith('NN') or t in ('NOUN','PROPN'): return wn.NOUN
    if t.startswith('VB') or t == 'VERB': return wn.VERB
    if t.startswith('JJ') or t == 'ADJ':  return wn.ADJ
    if t.startswith('RB') or t == 'ADV':  return wn.ADV
    return None
@lru_cache(maxsize=200000)
def _lookup_polar_one(word: str, tag: str) -> int:
    wn_pos = ptb_to_wn_pos(tag)
    if wn_pos is None:
        return 1
    syns = wn.synsets(word, pos=wn_pos)
    best = 0.0
    for syn in syns:
        try:
            s = swn.senti_synset(syn.name())
            val = s.pos_score() - s.neg_score()
            if abs(val) > abs(best):
                best = float(val)
        except Exception:
            continue
    return 2 if best > 1e-6 else 0 if best < -1e-6 else 1
def sentiword_polar_ids(words: List[str], tags: List[str]) -> List[int]:
    return [_lookup_polar_one(w, t) for w, t in zip(words, tags)]
def pad_trunc(seq, L, pad_value):
    return seq[:L] + [pad_value]*(L - len(seq)) if len(seq) < L else seq[:L]
def lin_interp_frames(arr, target_len=MAX_LEN):
    x = np.asarray(arr)
    if x.size == 0: return np.zeros((target_len,1), dtype=np.float32)
    if x.ndim == 1: x = x[:,None]
    T, D = x.shape
    if T == target_len:
        return x.astype(np.float32)
    src = np.linspace(0,1,T,endpoint=True)
    dst = np.linspace(0,1,target_len,endpoint=True)
    out = np.zeros((target_len, D), dtype=np.float32)
    for d in range(D):
        out[:, d] = np.interp(dst, src, x[:, d])
    return out
def resample_to_len(arr, target_len=MAX_LEN):
    x = lin_interp_frames(arr, target_len)
    return x.mean(axis=1) if SEQ_REDUCE == 'mean' else x
def compute_zscore(frames_list):
    mats = []
    for a in frames_list:
        aa = np.asarray(a)
        if aa.size == 0: continue
        if aa.ndim == 1: aa = aa[:,None]
        mats.append(aa.astype(np.float32))
    X = np.vstack(mats) if mats else np.zeros((1,8), dtype=np.float32)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std
def zscore(x, mean, std):
    x = np.asarray(x)
    if x.ndim == 1: x = x[:,None]
    return ((x-mean)/std).astype(np.float32)
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
def fit_gmm_codebook_from_frames(frames_list, n_clusters, mean, std, name=""):
    mats = []
    for a in frames_list:
        aa = np.asarray(a)
        if aa.size == 0: continue
        if aa.ndim == 1: aa = aa[:,None]
        mats.append(((aa.astype(np.float32) - mean)/std).astype(np.float32))
    X = np.vstack(mats) if mats else np.zeros((max(2, n_clusters), len(mean)), dtype=np.float32)
    log(f"GMM[{name}]: frames={X.shape[0]}, dim={X.shape[1]}, k={n_clusters}")
    try:
        km_init = KMeans(n_clusters=n_clusters, n_init=10, max_iter=100, random_state=RANDOM_STATE)
        km_init.fit(X)
        means_init = km_init.cluster_centers_
    except Exception as e:
        log(f"[WARN] KMeans initialization failed; using random initialization. Reason: {e}")
        means_init = None
    try:
        gmm = GaussianMixture(
            n_components=n_clusters,
            covariance_type='diag',
            reg_covar=1e-6,
            max_iter=300,
            random_state=RANDOM_STATE,
            n_init=1,
            init_params='kmeans' if means_init is None else 'random',
            verbose=0
        )
        if means_init is not None:
            gmm.means_init = means_init
        gmm.fit(X)
        log(f"GMM[{name}] done.")
        return gmm
    except Exception as e:
        log(f"[WARN] GMM[{name}] failed; falling back to KMeans. Reason: {e}")
        km = KMeans(n_clusters=n_clusters, max_iter=FALLBACK_KMEANS_MAX_ITER, n_init=10, random_state=RANDOM_STATE)
        km.fit(X)
        log(f"KMeans[{name}] done (fallback).")
        return km
def convert_split(split_dict: Dict[str, Any],
                  nlp,
                  cb_a, cb_v,
                  mean_a, std_a, mean_v, std_v,
                  split_name: str):
    N = len(split_dict['raw_text'])
    log(f"[{split_name}] samples={N}")
    out = []
    for i in range(N):
        words = safe_get_words(split_dict, i, TOKEN_MAX_LEN)
        tags = stanza_pos_tags(nlp, words)
        pos_ids   = pad_trunc([pos_tag_ids_from_tag(t) for t in tags], TOKEN_MAX_LEN, 4)
        polar_ids = pad_trunc(sentiword_polar_ids(words, tags), TOKEN_MAX_LEN, 1)
        a50 = lin_interp_frames(split_dict['audio'][i],  MAX_LEN)
        v50 = lin_interp_frames(split_dict['vision'][i], MAX_LEN)
        a_z = zscore(a50, mean_a, std_a)
        v_z = zscore(v50, mean_v, std_v)
        a_ids = cb_a.predict(a_z).astype(int).tolist()
        v_ids = cb_v.predict(v_z).astype(int).tolist()
        a_fixed = resample_to_len(split_dict['audio'][i],  MAX_LEN)
        v_fixed = resample_to_len(split_dict['vision'][i], MAX_LEN)
        sample = (words, np.array(v_fixed), np.array(a_fixed),
                  pos_ids, polar_ids, np.array(v_ids), np.array(a_ids))
        out.append((sample,
                    float(split_dict['regression_labels'][i]),
                    clean_seg_id(split_dict['id'][i])))
        if (i+1) % LOG_EVERY == 0:
            log(f"[{split_name}] processed {i+1}/{N}")
    log(f"[{split_name}] done.")
    if out:
        s, _, _ = out[0]
        log(f"[{split_name}] example: v_fixed={np.shape(s[1])}, a_fixed={np.shape(s[2])}, "
            f"pos={len(s[3])}, polar={len(s[4])}, v_ids={np.shape(s[5])}, a_ids={np.shape(s[6])}")
    return out
def main():
    log("==== Start offline data conversion ====")
    resource_root = prepare_stanza_dir(STANZA_RESOURCE_DIR)
    try:
        nlp = build_stanza_pipeline(resource_root)
    except Exception as e:
        die(f"Stanza initialization failed: {e}")
    if not os.path.isfile(INPUT_PKL):
        die(f"Input file not found: {INPUT_PKL}")
    shutil.copy(INPUT_PKL, INPUT_PKL + ".bak")
    log(f"Backup created: {INPUT_PKL}.bak")
    log(f"Loading {INPUT_PKL} ...")
    with open(INPUT_PKL, "rb") as f:
        data = pickle.load(f)
    keys = list(data.keys())
    log(f"Top-level keys = {keys}")
    if 'valid' in data and 'dev' not in data:
        data['dev'] = data.pop('valid')
        log("Renamed split 'valid' to 'dev'.")
    for need in ('train','dev','test'):
        if need not in data:
            die(f"Missing split: {need}")
    train, dev, test = data['train'], data['dev'], data['test']
    log(f"Sizes: train={len(train['raw_text'])}, dev={len(dev['raw_text'])}, test={len(test['raw_text'])}")
    log("[Zscore] computing train/audio ...")
    mean_a, std_a = compute_zscore(train['audio']); log(f"audio mean/std: {mean_a.shape}/{std_a.shape}")
    log("[Zscore] computing train/vision ...")
    mean_v, std_v = compute_zscore(train['vision']); log(f"vision mean/std: {mean_v.shape}/{std_v.shape}")
    log("[Codebook] fitting GMM (audio)...")
    cb_a = fit_gmm_codebook_from_frames(train['audio'], AUDIO_GMM_COMPONENTS, mean_a, std_a, name="audio")
    log("[Codebook] fitting GMM (vision)...")
    cb_v = fit_gmm_codebook_from_frames(train['vision'], VISUAL_GMM_COMPONENTS, mean_v, std_v, name="vision")
    log("[Convert] train ...")
    out_train = convert_split(train, nlp, cb_a, cb_v, mean_a, std_a, mean_v, std_v, "train")
    log("[Convert] dev ...")
    out_dev   = convert_split(dev,   nlp, cb_a, cb_v, mean_a, std_a, mean_v, std_v, "dev")
    log("[Convert] test ...")
    out_test  = convert_split(test,  nlp, cb_a, cb_v, mean_a, std_a, mean_v, std_v, "test")
    log(f"Saving to {OUTPUT_PKL} ...")
    with open(OUTPUT_PKL, "wb") as f:
        pickle.dump({'train': out_train, 'dev': out_dev, 'test': out_test}, f)
    log(f"Saved: {OUTPUT_PKL}")
if __name__ == "__main__":
    main()
