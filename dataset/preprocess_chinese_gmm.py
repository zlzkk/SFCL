import os, sys, time, pickle, shutil, inspect
import numpy as np
from typing import List, Dict, Any, Tuple
STANZA_RESOURCE_DIR = "./stanza_resources/zh"
INPUT_PKL  = "unaligned_39.pkl"
OUTPUT_PKL = "unaligned_3921.pkl"
LEXICON_DIR = "./1"
USE_JIEBA_PRETOKENIZE = True
USE_GPU = True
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
def force_offline_env():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["STANZA_RESOURCES_DEFAULT_VERSION"] = "local"
def prepare_stanza_dir(base_dir: str) -> str:
    base_dir = os.path.abspath(base_dir)
    log(f"Stanza resource root: {base_dir}")
    def _ok(p):
        return os.path.isdir(p) and os.listdir(p)
    for lang, pkg in (("zh-hans", "gsdsimp"), ("zh", "gsd"), ("zh", "ctb")):
        root = os.path.join(base_dir, lang, pkg)
        if _ok(os.path.join(root, "tokenize")) and _ok(os.path.join(root, "pos")):
            lang_dir = os.path.join(base_dir, lang)
            os.makedirs(lang_dir, exist_ok=True)
            for name in ['tokenize','pos','pretrain','forward_charlm','backward_charlm','lemma','depparse','sentiment','ner','constituency']:
                src = os.path.join(root, name)
                if os.path.isdir(src):
                    alias = os.path.join(lang_dir, name)
                    if not os.path.exists(alias):
                        try:
                            os.symlink(src, alias); log(f"[Alias] {lang}/{name} -> {src}")
                        except Exception:
                            shutil.copytree(src, alias); log(f"[CopyAlias] {lang}/{name} <- {src}")
            res = os.path.join(base_dir, "resources.json")
            if not os.path.isfile(res):
                log("[WARN] resources.json was not found under the resource root.")
            return base_dir
    flat_tok = os.path.join(base_dir, "tokenize")
    flat_pos = os.path.join(base_dir, "pos")
    if _ok(flat_tok) and _ok(flat_pos):
        log("[Compat] flat tokenize/pos layout detected; adapting to zh-hans/gsdsimp.")
        zh_pkg = os.path.join(base_dir, "zh-hans", "gsdsimp")
        os.makedirs(zh_pkg, exist_ok=True)
        for name in ['tokenize','pos','pretrain','forward_charlm','backward_charlm','lemma','depparse','sentiment','ner','constituency']:
            src = os.path.join(base_dir, name)
            if os.path.isdir(src):
                dst = os.path.join(zh_pkg, name)
                if not os.path.exists(dst):
                    try:
                        os.symlink(src, dst); log(f"[Link] {name}/ -> {dst}")
                    except Exception:
                        shutil.copytree(src, dst); log(f"[Copy] {name}/ -> {dst}")
        lang_dir = os.path.join(base_dir, "zh-hans")
        os.makedirs(lang_dir, exist_ok=True)
        for name in ['tokenize','pos','pretrain','forward_charlm','backward_charlm','lemma','depparse','sentiment','ner','constituency']:
            src = os.path.join(zh_pkg, name)
            if os.path.isdir(src):
                alias = os.path.join(lang_dir, name)
                if not os.path.exists(alias):
                    try:
                        os.symlink(src, alias); log(f"[Alias] zh-hans/{name} -> {src}")
                    except Exception:
                        shutil.copytree(src, alias); log(f"[CopyAlias] zh-hans/{name} <- {src}")
        res = os.path.join(base_dir, "resources.json")
        if not os.path.isfile(res):
            log("[WARN] resources.json was not found under the resource root.")
        return base_dir
    die("Chinese Stanza model not found. Place it under <base>/zh-hans/gsdsimp/, zh/gsd, zh/ctb, or put tokenize/ and pos/ directly under <base>.")
def build_stanza_pipeline(resource_root: str):
    force_offline_env()
    import stanza
    import stanza.resources.common as rc
    from stanza.pipeline.core import DownloadMethod
    rc.download_models = lambda *a, **k: None
    rc.request_file   = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Download is disabled in offline mode"))
    rc.download_file  = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Download is disabled in offline mode"))
    processors = "tokenize,pos"
    package = {"tokenize": "gsdsimp", "pos": "gsdsimp"}
    log(f"Initializing Stanza (LANG=zh-hans, processors={processors}, package={package}, GPU={USE_GPU})...")
    nlp = stanza.Pipeline(
        lang="zh-hans",
        processors=processors,
        package=package,
        dir=resource_root,
        use_gpu=USE_GPU,
        tokenize_pretokenized=USE_JIEBA_PRETOKENIZE,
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
_ZH_PUNCT_MAP = {
    '，': ',', '。': '.', '！': '!', '？': ')', '：': ':', '；': ';',
    '（': '(', '）': ')', '【': '[', '】': ']', '「': '"', '」': '"',
    '『': '"', '』': '"', '、': ',', '—': '-', '－': '-', '《': '<', '》': '>',
}
def _q2b(s: str) -> str:
    out = []
    for ch in s:
        code = ord(ch)
        if code == 0x3000:
            out.append(' ')
        elif 0xFF01 <= code <= 0xFF5E:
            out.append(chr(code - 0xFEE0))
        else:
            out.append(ch)
    return ''.join(out)
def normalize_zh(text: str) -> str:
    t = _q2b(str(text)).strip()
    t = ''.join(_ZH_PUNCT_MAP.get(c, c) for c in t)
    return t
POS_WORDS: set = set()
NEG_WORDS: set = set()
def _load_lexicon():
    global POS_WORDS, NEG_WORDS
    posf = os.path.join(LEXICON_DIR, 'positive.txt')
    negf = os.path.join(LEXICON_DIR, 'negative.txt')
    if not os.path.isfile(posf) or not os.path.isfile(negf):
        die(f"positive.txt and negative.txt were not found under LEXICON_DIR: {LEXICON_DIR}")
    def _read(fp):
        tried = []
        for enc in ("utf-8","utf-8-sig","gb18030","gbk","cp936","big5","big5hkscs"):
            try:
                with open(fp, 'r', encoding=enc, errors='strict') as f:
                    words = [w.strip() for w in f if w.strip()]
                if enc.lower() != 'utf-8':
                    log(f"[LEXICON] detected {os.path.basename(fp)} encoding: {enc}; converted automatically.")
                return set(words)
            except Exception:
                tried.append(enc)
                continue
        with open(fp, 'rb') as f:
            words = set(line.decode('utf-8', errors='ignore').strip() for line in f if line.strip())
        log(f"[WARN] {os.path.basename(fp)} was read with utf-8(ignore). Tried: {', '.join(tried)}")
        return words
    POS_WORDS = _read(posf)
    NEG_WORDS = _read(negf)
    both = POS_WORDS & NEG_WORDS
    if both:
        NEG_WORDS -= both
        log(f"[WARN] found {len(both)} overlapping lexicon entries; positive polarity is used.")
    log(f"Sentiment lexicon loaded: pos={len(POS_WORDS)}, neg={len(NEG_WORDS)}")
    if USE_JIEBA_PRETOKENIZE:
        import jieba
        for w in POS_WORDS:
            if len(w) >= 2:
                jieba.add_word(w, freq=10_000)
        for w in NEG_WORDS:
            if len(w) >= 2:
                jieba.add_word(w, freq=10_000)
        for m in ["很","非常","特别","挺","太","有点","有些","有些许","有点儿"]:
            jieba.add_word(m, freq=8_000)
        log("[JIEBA] sentiment words and degree adverbs were added to jieba.")
NEGATORS = {'不','没','沒有','无','非','别','未','勿','甭','毫不','难以','无法','别再','莫','并不','不是'}
INTENS_DOWN = {'有点','有點','有一点','稍微','略','还算','還算','有些','有些许'}
BARRIERS = {',', '.', '!', ')', ';', ':'}
EMO_POS = {'哈哈','嘿嘿','lol','233','赞','棒','真好','开心'}
EMO_NEG = {'呵呵','唉','呸','气死','无语','滚'}
def extract_words_tags(nlp, raw_text: str, max_len: int) -> Tuple[List[str], List[str]]:
    if USE_JIEBA_PRETOKENIZE:
        import jieba
        words = list(jieba.cut(normalize_zh(raw_text)))
        words = [w for w in words if w.strip()]
        words = words[:max_len]
        if not words:
            return [], []
        doc = nlp([words])
        tags = [w.xpos or w.upos for s in doc.sentences for w in s.words][:len(words)]
        return words, tags
    else:
        doc = nlp(normalize_zh(raw_text))
        words = [w.text for s in doc.sentences for w in s.words][:max_len]
        tags  = [w.xpos or w.upos for s in doc.sentences for w in s.words][:max_len]
        return words, tags
def pos_tag_ids_from_tag(tag: str) -> int:
    t = (tag or "").upper()
    if t in ("VERB", "AUX"):
        return 0
    if t == "ADJ":
        return 1
    if t == "ADV":
        return 2
    if t in ("NOUN", "PROPN", "PRON"):
        return 3
    if t.startswith("V"):
        return 0
    if t.startswith("AD"):
        return 2
    if t.startswith("A"):
        return 1
    if t.startswith("N"):
        return 3
    return 4
def _invert(p: int) -> int:
    return 2 if p == 0 else 0 if p == 2 else 1
def sentiword_polar_ids(words: List[str], tags: List[str]) -> List[int]:
    W = len(words)
    norm = [normalize_zh(w) for w in words]
    base = []
    for w in norm:
        if (w in POS_WORDS) or any(w.endswith(e) for e in EMO_POS):
            base.append(2)
        elif (w in NEG_WORDS) or any(w.endswith(e) for e in EMO_NEG):
            base.append(0)
        else:
            base.append(1)
    out = base[:]
    last_bar = -1
    for i in range(W):
        wi = norm[i]
        if wi in BARRIERS:
            last_bar = i
            continue
        L = max(last_bar + 1, i - 3)
        window = norm[L:i]
        if any(w in INTENS_DOWN for w in window) and out[i] != 1:
            out[i] = 1
        if sum(w in NEGATORS for w in window) % 2 == 1:
            out[i] = _invert(out[i])
    return out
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
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
def fit_gmm_codebook_from_frames(frames_list, n_clusters, mean, std, name=""):
    mats = []
    for a in frames_list:
        aa = np.asarray(a)
        if aa.size == 0:
            continue
        if aa.ndim == 1:
            aa = aa[:, None]
        mats.append(((aa.astype(np.float32) - mean) / std).astype(np.float32))
    X = np.vstack(mats) if mats else np.zeros((max(2, n_clusters), len(mean)), dtype=np.float32)
    if X.shape[0] > 0:
        try:
            X = np.unique(X, axis=0)
        except Exception:
            pass
    log(f"GMM[{name}] done (cov={cfg['covariance_type']}, reg={cfg['reg_covar']}, n_init={cfg['n_init']}, it={cfg['max_iter']}).")
    means_init = None
    try:
        km_init = KMeans(n_clusters=n_clusters, n_init=10, max_iter=100, random_state=RANDOM_STATE)
        km_init.fit(X)
        means_init = km_init.cluster_centers_
    except Exception as e:
        log(f"[WARN] KMeans initialization failed; using random initialization. Reason: {e}")
    trial_cfgs = [
        dict(covariance_type="diag",      reg_covar=1e-4, n_init=5, max_iter=500),
        dict(covariance_type="tied",      reg_covar=1e-3, n_init=5, max_iter=500),
        dict(covariance_type="spherical", reg_covar=1e-3, n_init=5, max_iter=500),
    ]
    for cfg in trial_cfgs:
        try:
            gmm = GaussianMixture(
                n_components=n_clusters,
                random_state=RANDOM_STATE,
                init_params="kmeans",
                **cfg
            )
            if means_init is not None:
                gmm.means_init = means_init
            gmm.fit(X)
            log(f"GMM[{name}] done (cov={cfg['covariance_type']}, reg={cfg['reg_covar']}, n_init={cfg['n_init']}, it={cfg['max_iter']}).")
            return gmm
        except Exception as e:
            log(f"[WARN] GMM[{name}] configuration {cfg['covariance_type']} failed: {e}")
    try:
        bgmm = BayesianGaussianMixture(
            n_components=n_clusters,
            covariance_type="diag",
            reg_covar=1e-3,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=0.5,
            random_state=RANDOM_STATE,
            max_iter=500,
            n_init=1,
            init_params="kmeans",
        )
        if means_init is not None:
            bgmm.means_init = means_init
        bgmm.fit(X)
        log(f"BayesianGMM[{name}] done.")
        return bgmm
    except Exception as e:
        log(f"[WARN] BayesianGMM[{name}] failed: {e}")
    log("[WARN] all GMM attempts failed; falling back to KMeans.")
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
    pos_tok = neg_tok = toks = 0
    vis_all_same = 0
    aud_all_same = 0
    for i in range(N):
        raw = split_dict['raw_text'][i]
        words, tags = extract_words_tags(nlp, raw, TOKEN_MAX_LEN)
        pos_ids   = pad_trunc([pos_tag_ids_from_tag(t) for t in tags], TOKEN_MAX_LEN, 4)
        polar_ids = pad_trunc(sentiword_polar_ids(words, tags), TOKEN_MAX_LEN, 1)
        L = min(len(words), TOKEN_MAX_LEN)
        toks += L
        pos_tok += sum(1 for t in polar_ids[:L] if t == 2)
        neg_tok += sum(1 for t in polar_ids[:L] if t == 0)
        a50 = lin_interp_frames(split_dict['audio'][i],  MAX_LEN)
        v50 = lin_interp_frames(split_dict['vision'][i], MAX_LEN)
        a_z = zscore(a50, mean_a, std_a)
        v_z = zscore(v50, mean_v, std_v)
        a_ids = cb_a.predict(a_z).astype(int).tolist()
        v_ids = cb_v.predict(v_z).astype(int).tolist()
        v_ids_np = np.asarray(v_ids)
        a_ids_np = np.asarray(a_ids)
        if np.unique(v_ids_np).size == 1:
            vis_all_same += 1
        if np.unique(a_ids_np).size == 1:
            aud_all_same += 1
        if i < 3:
            log(f"[{split_name}] sample {i} unique(v_ids)={np.unique(v_ids_np).size}, "
                f"unique(a_ids)={np.unique(a_ids_np).size}  head_v={v_ids[:10]} head_a={a_ids[:10]}")
        a_fixed = resample_to_len(split_dict['audio'][i],  MAX_LEN)
        v_fixed = resample_to_len(split_dict['vision'][i], MAX_LEN)
        sample = (words, np.array(v_fixed), np.array(a_fixed),
                  pos_ids, polar_ids, np.array(v_ids), np.array(a_ids))
        out.append((sample,
                    float(split_dict['regression_labels'][i]),
                    str(split_dict['id'][i]).replace('$_$', '_')))
        if (i+1) % LOG_EVERY == 0:
            log(f"[{split_name}] processed {i+1}/{N}")
    log(f"[{split_name}] done.")
    if out:
        s, _, _ = out[0]
        log(f"[{split_name}] example: v_fixed={np.shape(s[1])}, a_fixed={np.shape(s[2])}, "
            f"pos={len(s[3])}, polar={len(s[4])}, v_ids={np.shape(s[5])}, a_ids={np.shape(s[6])}")
    hit_rate = 100.0 * (pos_tok + neg_tok) / max(1, toks)
    log(f"[{split_name}] lexicon hit rate={hit_rate:.2f}% (pos_tok={pos_tok}, neg_tok={neg_tok})")
    if N > 0:
        log(f"[{split_name}] visual single-ID ratio={vis_all_same/N:.3f} audio single-ID ratio={aud_all_same/N:.3f}")
    return out
def main():
    log("==== Start offline Chinese data conversion ====")
    resource_root = prepare_stanza_dir(STANZA_RESOURCE_DIR)
    _load_lexicon()
    try:
        nlp = build_stanza_pipeline(resource_root)
    except Exception as e:
        die(f"Stanza initialization failed: {e}")
    if not os.path.isfile(INPUT_PKL):
        die(f"Input file not found: {INPUT_PKL}")
    if not os.path.isfile(INPUT_PKL + ".bak"):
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
