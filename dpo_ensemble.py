# ## 1. Ayarlar

import os, sys, re, gc, json, math, time, random
from collections import defaultdict
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
from torch.utils.checkpoint import checkpoint
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model

QUICK      = "--quick" in sys.argv     # hızlı kod denemesi (sonuçları anlamsızdır)
DEVAM_ET   = True                      # validation kazancı 2 puanın altında kalsa da devam et
RUN_NAME = "run"
MODEL    = "Qwen/Qwen2.5-1.5B-Instruct"
SEED     = 42

# Grup -> NuminaMath-1.5 problem_type değerleri
GROUPS = {"A": ["Algebra"], "B": ["Geometry"], "C": ["Number Theory", "Combinatorics"]}
GROUP_NAMES = {"A": "Cebir", "B": "Geometri", "C": "Sayılar+Kombinatorik"}
# Sorular önce ilk kaynaktan alınır, yetmezse sıradakine geçilir (kolaydan zora yaklaşık sıra).
SOURCES = ["cn_k12", "synthetic_math", "metamath", "orca_math", "cn_contest", "amc_aime", "number_theory", "olympiads", "aops_forum"]

CFG = dict(
    pool_per_group=8000,     # çift aranacak en fazla eğitim sorusu
    target_q=2000,           # grup başına çift çıkan soru hedefi (ödev: en az 2000)
    chunk_q=500,             # hedefe ulaşıldı mı diye bakma aralığı
    val_per_group=200,       # ayar seçimi için
    test_per_group=500,      # son ölçüm için, ayar seçiminde KULLANILMAZ
    n_math500=500,           # dış test
    # cevap üretimi
    samples=4, temperature=0.8, top_p=0.95, max_new_tokens=768, gen_batch=384,
    # DPO
    max_len=1280, lora_r=16, lora_alpha=32,
    beta=0.1, dpo_epochs=1, dpo_micro=8, dpo_accum=2,
    # (öğrenme oranı, dpop_lambda, nll_alpha): kısa taramada denenir, doğrulamada en iyisi bütün modellerde kullanılır
    # Önceki bulgular: (1e-4, 0, 0) modeli bozdu; (2e-5, 5, 0) ve (5e-5, 5, 0) neredeyse hiçbir şey değiştirmedi.
    sweep=[(2e-5, 0.0, 0.0), (5e-5, 1.0, 0.0), (5e-5, 0.0, 1.0), (5e-5, 0.0, 10.0)], sweep_per_group=500, min_gain=2.0,
    # OPD
    opd_steps=150, opd_per_group=16, opd_micro=16, opd_lr=1e-4,
    opd_max_new_tokens=512, opd_temperature=1.0,
    save_every=50,
)
if QUICK:
    CFG.update(pool_per_group=48, target_q=8, chunk_q=24, val_per_group=8, test_per_group=8, n_math500=8,
               dpo_accum=2, sweep=[(2e-5, 0.0, 0.0), (5e-5, 0.0, 1.0)], sweep_per_group=8, opd_steps=3, opd_per_group=4, save_every=2)

ROOT = "/content/dpo_ensemble" if os.path.isdir("/content") else "./dpo_ensemble"
OUT = f"{ROOT}/{'quick' if QUICK else RUN_NAME}"
os.makedirs(OUT, exist_ok=True)

# Kayıtlı ayarlar farklıysa eski sonuçlarla karışmasın diye dur.
# Kartın belleğine göre parça boyları: adım başına 16 çift değişmez, yalnızca hız ve bellek değişir.
if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 20e9:
    CFG.update(gen_batch=96, dpo_accum=CFG["dpo_accum"] * CFG["dpo_micro"] // 2, dpo_micro=2, opd_micro=4)
HIZ = ("gen_batch", "dpo_micro", "dpo_accum", "opd_micro")
stamp = json.dumps(dict(model=MODEL, seed=SEED, groups=GROUPS, sources=SOURCES, **{k: v for k, v in CFG.items() if k not in HIZ}), sort_keys=True)
stamp_path = f"{OUT}/config.json"
if os.path.exists(stamp_path):
    assert open(stamp_path).read() == stamp, "Ayarlar bu klasördekinden farklı: RUN_NAME'i değiştir (QUICK ise quick klasörünü sil)."
else:
    with open(stamp_path, "w") as f: f.write(stamp)

import shutil

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# T4 bf16'yı donanımda desteklemez, bu yüzden orada fp16 kullanılır.
if DEVICE == "cpu":
    raise SystemExit("GPU yok! Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU seç, sonra tekrar çalıştır.")
else:
    DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    print(torch.cuda.get_device_name(0), DTYPE)
print("Kayıt klasörü:", OUT)

def display(df):
    print(df.to_string())

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

# ## 2. Cevap kontrolü
# Önce sadeleştirilmiş metin eşitliğine, tutmazsa `math-verify` ile matematiksel denkliğe bakılır.

from math_verify import parse, verify

def boxed(text):
    """Metindeki son \\boxed{...} içeriği; yoksa None."""
    i = text.rfind("\\boxed{")
    if i < 0: return None
    j = i + len("\\boxed{"); start, depth = j, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0); j += 1
    return text[start:j-1] if depth == 0 else None

def norm(s):
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\ ", "").replace("\\$", "").replace("$", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\(?:text|mbox|mathrm)\{([^{}]*)\}", r"\1", s)
    return re.sub(r"\s+", "", s).rstrip(".")

def is_correct(response, gold):
    pred = boxed(response)
    if pred is None: return False
    if norm(pred) == norm(gold): return True
    try:
        return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except Exception:
        return False

assert is_correct(r"\boxed{\dfrac{1}{2}}", r"\frac{1}{2}") and is_correct(r"\boxed{0.5}", r"\frac{1}{2}")
assert not is_correct(r"\boxed{3}", "4") and not is_correct("cevap 4", "4")

# ## 3. Veri: NuminaMath-1.5
# Elenenler: ispat ve çoktan seçmeli sorular, geçersiz işaretlenenler, cevabı eksik ya da çok uzun olanlar,
# şekle bakmayı gerektirenler, çok parçalı sorular, tekrarlar ve MATH-500'de bulunanlar.

key = lambda p: re.sub(r"[^a-z0-9]", "", p.lower())
SKIP = re.compile(r"!\[|<img|https?://|as shown|shown in|\bfigures?\b|\bfig\.|\bdiagrams?\b|illustrat|"
                  r"\(\s*1\s*\).*\(\s*2\s*\)|\(\s*(?:I|Ⅰ)\s*\).*\(\s*(?:II|Ⅱ)\s*\)|\bprove\b|show that", re.I | re.S)

math500 = [dict(id=f"math500-{i}", group="MATH500", problem=r["problem"], answer=r["answer"])
           for i, r in enumerate(load_dataset("HuggingFaceH4/MATH-500", split="test"))][:CFG["n_math500"]]

cols = ["problem", "answer", "problem_type", "question_type", "problem_is_valid", "solution_is_valid", "source"]
type2group = {t: g for g, ts in GROUPS.items() for t in ts}

def candidate(r):
    a = (r["answer"] or "").strip()
    return (r["problem_type"] in type2group and r["source"] in SOURCES and r["question_type"] == "math-word-problem"
            and r["problem_is_valid"] == "Yes" and r["solution_is_valid"] == "Yes"
            and 0 < len(a) <= 40 and a.lower() not in ("proof", "notfound")
            and 20 <= len(r["problem"]) <= 1200 and not SKIP.search(r["problem"]))

def select_questions():
    """Tarama sırasında RAM'de yalnızca sıra numarası ve kaynak tutulur, metinler yalnızca seçilenler için okunur."""
    raw = load_dataset("AI-MO/NuminaMath-1.5", split="train").select_columns(cols)
    seen = {hash(key(r["problem"])) for r in load_dataset("HuggingFaceH4/MATH-500", split="test")}
    cand, off = {g: [] for g in GROUPS}, 0
    for b in raw.iter(batch_size=2000):
        n = len(b["problem"])
        for j in range(n):
            r = {c: b[c][j] for c in cols}
            if candidate(r) and (k := hash(key(r["problem"]))) not in seen:
                seen.add(k); cand[type2group[r["problem_type"]]].append((off + j, r["source"]))
        off += n
    print("Uygun soru sayısı (grup x kaynak):")
    display(pd.DataFrame({GROUP_NAMES[g]: pd.Series([s for _, s in v]).value_counts() for g, v in cand.items()}).fillna(0).astype(int))
    data = {}
    for g, v in cand.items():
        random.Random(SEED).shuffle(v); v.sort(key=lambda t: SOURCES.index(t[1]))
        v = v[:CFG["val_per_group"] + CFG["test_per_group"] + CFG["pool_per_group"]]
        random.Random(SEED + 1).shuffle(v)      # üç küme de aynı kaynak dağılımından gelsin
        rows = raw.select([i for i, _ in v])
        data[g] = [dict(id=f"numina-{i}", group=g, source=s, problem=r["problem"], answer=r["answer"].strip())
                   for (i, s), r in zip(v, rows)]
    return data

# Seçilen sorular kaydedilir, yeniden çalıştırınca büyük veri kümesi bir daha taranmaz.
data_path = f"{OUT}/sorular.json"
if not os.path.exists(data_path):
    data = select_questions(); gc.collect()
    with open(data_path + ".tmp", "w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False)
    os.replace(data_path + ".tmp", data_path)
with open(data_path, encoding="utf-8") as f: data = json.load(f)

train, val, test = {}, [], []
nv, nt = CFG["val_per_group"], CFG["test_per_group"]
for g, v in data.items():
    val += v[:nv]; test += v[nv:nv + nt]; train[g] = v[nv + nt:]
    print(f"{GROUP_NAMES[g]}: eğitim havuzu {len(train[g])}, doğrulama {nv}, test {nt}")
    if len(train[g]) < CFG["target_q"]: print("  UYARI: havuz hedeften küçük, SKIP filtresini ya da SOURCES'ı genişlet.")
for g in GROUPS: print(f"\n[{GROUP_NAMES[g]}] {train[g][0]['problem']}\n-> {train[g][0]['answer']}")

# ## 4. Model yükleme ve cevap üretimi

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
EOS  = tok.convert_tokens_to_ids("<|im_end|>")
STOP = sorted({EOS, tok.convert_tokens_to_ids("<|endoftext|>")})
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."

def prompt_ids(problem):
    text = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem}],
                                   tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]

def load_base():
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE, attn_implementation="sdpa", device_map={"": DEVICE})   # doğrudan GPU'ya yükle

def new_lora(base, name="default"):
    return get_peft_model(base, LoraConfig(
        r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]), adapter_name=name)

def load_adapter(path):
    base = load_base()
    return PeftModel.from_pretrained(base, path) if path else base

def free():
    gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()

@torch.no_grad()
def generate(model, prompts, max_new_tokens, sample=False, temperature=1.0, top_p=1.0):
    """prompts: token listeleri. Dönen: üretilen token listeleri (bittiyse sonunda bitiş token'ı vardır)."""
    model.eval()
    L = max(map(len, prompts))
    ids  = torch.tensor([[tok.pad_token_id] * (L - len(p)) + p for p in prompts], device=DEVICE)
    mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=DEVICE)
    kw = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0) if sample else \
         dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    # repetition_penalty=1.0: Qwen'in varsayılan 1.1 değeri örneklemeyi modelin gerçek dağılımından uzaklaştırır
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, use_cache=True,
                         repetition_penalty=1.0, eos_token_id=STOP, pad_token_id=tok.pad_token_id, **kw)
    res = []
    for seq in out[:, L:].tolist():
        end = next((i for i, t in enumerate(seq) if t in STOP), len(seq) - 1)
        res.append(seq[:end + 1])
    return res

def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try: rows.append(json.loads(line))
                except json.JSONDecodeError: pass      # kopma anında yarım kalan satır
    return rows

def generate_to_file(model, rows, path, n_samples=1, sample=False):
    """Her (soru, örnek no) için cevap üretip dosyaya ekler; dosyada olanları atlar."""
    done = {(r["id"], r["k"]) for r in read_jsonl(path)}
    todo = [(r, k) for r in rows for k in range(n_samples) if (r["id"], k) not in done]
    todo.sort(key=lambda t: len(t[0]["problem"]), reverse=True)     # bellek sorunu varsa en başta çıksın
    if done and todo:
        with open(path, "a") as f: f.write("\n")       # yarım satır kaldıysa kapat
    bs, i, t0 = CFG["gen_batch"], 0, time.time()
    while i < len(todo):
        batch, oom = todo[i:i + bs], False
        try:
            outs = generate(model, [prompt_ids(r["problem"]) for r, _ in batch], CFG["max_new_tokens"],
                            sample, CFG["temperature"], CFG["top_p"])
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            assert bs > 1, "Tek soru bile belleğe sığmadı"
            free(); bs = max(1, bs * 2 // 3); continue
        with open(path, "a", encoding="utf-8") as f:
            for (r, k), o in zip(batch, outs):
                text = tok.decode(o, skip_special_tokens=True)
                f.write(json.dumps(dict(id=r["id"], k=k, group=r["group"], response=text, n_tokens=len(o),
                                        finished=o[-1] in STOP, correct=is_correct(text, r["answer"])), ensure_ascii=False) + "\n")
        bs = min(CFG["gen_batch"], bs + 16)      # uzun sorular geçince yeniden büyüt
        i += len(batch); el = (time.time() - t0) / 60
        print(f"\r{i}/{len(todo)}  geçen {el:.1f} dk, kalan ~{el / i * (len(todo) - i):.0f} dk   ", end="")
    if todo: print()

def evaluate(name, adapter, rows, split):
    """Açgözlü (greedy) üretimle doğruluk ölçer."""
    path = f"{OUT}/eval_{split}_{name}.jsonl"
    if len(read_jsonl(path)) < len(rows):
        print(name, split); model = load_adapter(adapter)
        generate_to_file(model, rows, path); del model; free()
    return read_jsonl(path)

def acc_row(res):
    d = pd.DataFrame(res); s = d.groupby("group")["correct"].mean() * 100
    n = d[d["group"] != "MATH500"]
    return {**{GROUP_NAMES.get(g, g): s[g] for g in s.index}, "Toplam": n["correct"].mean() * 100,
            "Yarıda kalan %": (1 - d["finished"].mean()) * 100}

def show(res):
    display(pd.DataFrame({m: acc_row(r) for m, r in res.items()}).T.round(1))

# ## 5. M0: başlangıç başarısı (doğrulama kümesi)

val_res = {"M0": evaluate("M0", None, val, "val")}
show(val_res)

# ## 6. DPO çiftleri
# M0 her soruya `samples` kadar cevap üretir. Aynı soruda hem doğru hem yanlış cevap varsa çift oluşur (soru başına bir çift).
# Her grupta `target_q` soruya ulaşınca durulur. Yanlış cevap, uzunluğu doğru cevaba en yakın olanlardan seçilir:
# böylece model doğruluk yerine uzunluğu öğrenmez.

pairs_path = f"{OUT}/pairs.jsonl"

def build_pairs(g, rows):
    by_id, out = defaultdict(list), []
    for s in read_jsonl(f"{OUT}/samples_{g}.jsonl"): by_id[s["id"]].append(s)
    for r in rows:
        n_p = len(prompt_ids(r["problem"])) + 2
        S = [s for s in by_id[r["id"]] if n_p + s["n_tokens"] <= CFG["max_len"]]
        good = [s for s in S if s["correct"] and s["finished"]]
        # Önce bitmiş ama sonucu yanlış cevaplar, yoksa sınıra kadar bitirilememiş cevaplar rejected olur.
        bad = [s for s in S if not s["correct"] and s["finished"] and boxed(s["response"]) is not None] or \
              [s for s in S if not s["correct"] and not s["finished"]]
        if not good or not bad: continue
        *_, c, w = min(((abs(c["n_tokens"] - w["n_tokens"]), c["k"], w["k"], c, w) for c in good for w in bad), key=lambda t: t[:3])
        out.append(dict(id=r["id"], group=g, problem=r["problem"], chosen=c["response"], rejected=w["response"],
                        n_chosen=c["n_tokens"], n_rejected=w["n_tokens"], rejected_finished=w["finished"]))
    return out[:CFG["target_q"]]

if not os.path.exists(pairs_path):
    model, all_pairs = load_base(), []
    for g in GROUPS:
        for end in range(CFG["chunk_q"], len(train[g]) + CFG["chunk_q"], CFG["chunk_q"]):
            set_seed(SEED + end)
            generate_to_file(model, train[g][:end], f"{OUT}/samples_{g}.jsonl", CFG["samples"], sample=True)
            P = build_pairs(g, train[g][:end])
            print(f"{GROUP_NAMES[g]}: {min(end, len(train[g]))} soru denendi, {len(P)}/{CFG['target_q']} çift")
            if len(P) >= CFG["target_q"]: break
        all_pairs += P
    del model; free()
    with open(pairs_path + ".tmp", "w", encoding="utf-8") as f:
        for p in all_pairs: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    os.replace(pairs_path + ".tmp", pairs_path)

pairs = read_jsonl(pairs_path)
for g in GROUPS:
    assert any(p["group"] == g for p in pairs), f"{GROUP_NAMES[g]}: hiç çift çıkmadı, samples_{g}.jsonl içindeki cevaplara bak, sonra pairs.jsonl dosyasını sil"
display(pd.DataFrame(pairs).groupby("group").agg(soru=("id", "nunique"), doğru_uzunluk=("n_chosen", "mean"),
                                                 yanlış_uzunluk=("n_rejected", "mean"), bitmiş_yanlış_oranı=("rejected_finished", "mean")).rename(index=GROUP_NAMES).round(2))
for g in GROUPS:
    n = sum(p["group"] == g for p in pairs)
    if not QUICK and n < 2000: print(f"UYARI: {GROUP_NAMES[g]} uzmanında {n} soru var, ödev en az 2000 istiyor. pool_per_group'u artır.")

# ## 7. DPO eğitimi (M1, M2, M3, M4)
# $L = -\log \sigma\big(\beta[(\log\pi(y_w)-\log\pi_{ref}(y_w)) - (\log\pi(y_l)-\log\pi_{ref}(y_l))]\big)$
#
# Referans model, aynı modelin LoRA'sı kapatılmış halidir (M0). Belleğe ikinci model yüklenmez.

def make_batch(prompts, responses):
    """Sağdan doldurulmuş giriş, dikkat maskesi ve cevap token'larını tahmin eden konumların maskesi."""
    L = max(len(p) + len(r) for p, r in zip(prompts, responses)); ids, att, pos = [], [], []
    for p, r in zip(prompts, responses):
        n = len(p) + len(r)
        ids.append(p + r + [tok.pad_token_id] * (L - n)); att.append([1] * n + [0] * (L - n))
        pos.append([0] * (len(p) - 1) + [1] * len(r) + [0] * (L - n + 1))
    t = lambda x: torch.tensor(x, device=DEVICE)
    return t(ids), t(att), t(pos).bool()

def hidden(model, ids, att, pos):
    """Yalnızca cevap konumlarının son gizli durumları: tüm logit'leri tutmak T4'e sığmaz."""
    h = model.get_base_model().model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    return h[pos]

def chunked(fn, *tensors, size=256):
    """fn'i parça parça uygular; geri yayılımda logit'leri saklamak yerine yeniden hesaplar."""
    out = []
    for parts in zip(*[t.split(size) for t in tensors]):
        out.append(checkpoint(fn, *parts, use_reentrant=False) if torch.is_grad_enabled() else fn(*parts))
    return torch.cat(out)

def seq_logps(model, ids, att, pos):
    head = model.get_base_model().lm_head
    h, y = hidden(model, ids, att, pos), ids.roll(-1, 1)[pos]
    lp = chunked(lambda h, y: head(h).float().log_softmax(-1).gather(-1, y[:, None])[:, 0], h, y)
    row = torch.arange(len(ids), device=DEVICE)[:, None].expand_as(pos)[pos]
    return torch.zeros(len(ids), device=DEVICE).index_add(0, row, lp)

class Trainer:
    """Optimizer, fp16 ölçekleme ve kaldığı yerden devam."""
    def __init__(self, model, lr, total, path, adapter="default"):
        self.model, self.path, self.adapter, self.total, self.step, self.log = model, path, adapter, total, 0, []
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=0.0)
        self.sched = get_cosine_schedule_with_warmup(self.opt, max(1, total // 10), total)
        self.scaler = torch.amp.GradScaler(DEVICE, enabled=DTYPE == torch.float16, init_scale=2.0**12)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if os.path.exists(f"{path}/state.pt"):
            s = torch.load(f"{path}/state.pt", map_location=DEVICE, weights_only=False)
            with torch.no_grad():
                for p, q in zip(self.params, s["params"]): p.copy_(q)
            self.opt.load_state_dict(s["opt"]); self.sched.load_state_dict(s["sched"]); self.scaler.load_state_dict(s["scaler"])
            self.step, self.log = s["step"], s["log"]; print("Devam ediliyor, adım", self.step)
    def backward(self, loss): self.scaler.scale(loss).backward()
    def update(self, info):
        assert math.isfinite(sum(info.values())), "Kayıp NaN/inf oldu: öğrenme oranını düşür"
        self.scaler.unscale_(self.opt)
        info["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(self.params, 1.0))
        self.scaler.step(self.opt); self.scaler.update(); self.opt.zero_grad(set_to_none=True); self.sched.step()
        self.step += 1; self.log.append(dict(step=self.step, **info))
        if self.step % CFG["save_every"] == 0 and self.step < self.total: self.save_state()
    def save_state(self):
        os.makedirs(self.path, exist_ok=True)
        torch.save(dict(params=[p.data for p in self.params], opt=self.opt.state_dict(), sched=self.sched.state_dict(),
                        scaler=self.scaler.state_dict(), step=self.step, log=self.log), f"{self.path}/state.tmp")
        os.replace(f"{self.path}/state.tmp", f"{self.path}/state.pt")
    def finish(self):
        self.model.save_pretrained(self.path, selected_adapters=[self.adapter])
        pd.DataFrame(self.log).to_csv(f"{self.path}/log.csv", index=False)
        with open(f"{self.path}/DONE", "w") as f: f.write("ok")
        if os.path.exists(f"{self.path}/state.pt"): os.remove(f"{self.path}/state.pt")

REF_PATH = f"{OUT}/ref.jsonl"
def reference_logps(data):
    """Referans modelin (M0) olasılıkları değişmez: bir kez hesaplanır, bütün eğitimlerde kullanılır."""
    R = {r["id"]: r for r in read_jsonl(REF_PATH)}
    todo = sorted([p for p in data if p["id"] not in R], key=lambda p: p["n_chosen"] + p["n_rejected"])
    if todo:
        model = new_lora(load_base()); model.eval(); t0, m = time.time(), CFG["dpo_micro"]
        with torch.no_grad(), model.disable_adapter():
            for i in range(0, len(todo), m):
                P, C, W = zip(*[encode_pair(p) for p in todo[i:i + m]]); n = len(P)
                lp = seq_logps(model, *make_batch(list(P) * 2, list(C) + list(W))).tolist()
                with open(REF_PATH, "a") as f:
                    for j, p in enumerate(todo[i:i + m]): f.write(json.dumps(dict(id=p["id"], c=lp[j], r=lp[n + j])) + "\n")
                print(f"\rreferans {i + n}/{len(todo)}  {(time.time() - t0) / 60:.1f} dk   ", end="")
        print(); del model; free()
    return {r["id"]: (r["c"], r["r"]) for r in read_jsonl(REF_PATH)}

def encode_pair(p):
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    return prompt_ids(p["problem"]), enc(p["chosen"]) + [EOS], enc(p["rejected"]) + ([EOS] if p["rejected_finished"] else [])

def train_dpo(name, data, lr, lam, alpha):
    path = f"{OUT}/{name}"
    if os.path.exists(f"{path}/DONE"): print(name, "hazır"); return path
    assert data, f"{name}: DPO çifti yok"
    set_seed(SEED); model = new_lora(load_base())
    items = [encode_pair(p) + REF[p["id"]] for p in data]
    per_step, order = CFG["dpo_micro"] * CFG["dpo_accum"], []
    for e in range(CFG["dpo_epochs"]):
        idx = list(range(len(items))); random.Random(SEED + e).shuffle(idx); order += idx
    total = math.ceil(len(order) / per_step)
    tr = Trainer(model, lr, total, path); model.train(); t0, s0 = time.time(), tr.step
    print(f"{name}: {len(items)} çift, {total} adım, lr={lr}, lambda={lam}, nll={alpha}")
    while tr.step < total:
        step_idx = order[tr.step * per_step:(tr.step + 1) * per_step]; info = defaultdict(float)
        for i in range(0, len(step_idx), CFG["dpo_micro"]):
            mb = [items[j] for j in step_idx[i:i + CFG["dpo_micro"]]]; n = len(mb)
            batch = make_batch([m[0] for m in mb] * 2, [m[1] for m in mb] + [m[2] for m in mb])
            ref = torch.tensor([m[3] for m in mb] + [m[4] for m in mb], device=DEVICE)
            d = seq_logps(model, *batch) - ref
            margin = d[:n] - d[n:]
            # DPOP: doğru cevabın olasılığı referansın altına düşerse ceza (lam=0 -> bildiğimiz DPO)
            z = margin - lam * F.relu(-d[:n])
            # RPO: DPO kaybına, doğru cevabı doğrudan öğreten terim (token başına ortalama NLL) eklenir
            nll = -(d[:n] + ref[:n]) / torch.tensor([len(m[1]) for m in mb], device=DEVICE)
            loss = (-F.logsigmoid(CFG["beta"] * z) + alpha * nll).sum() / len(step_idx)
            tr.backward(loss)
            info["loss"] += loss.item()
            info["nll"] += nll.detach().sum().item() / len(step_idx)
            info["margin"] += margin.detach().sum().item() / len(step_idx)
            info["d_chosen"] += d[:n].detach().sum().item() / len(step_idx)   # çok düşerse model bozuluyor demektir
            info["pref_acc"] += (margin.detach() > 0).sum().item() / len(step_idx)
        tr.update(info)
        if tr.step % 5 == 0 or tr.step == total:
            print(f"\r{tr.step}/{total} kayıp {info['loss']:.3f} fark {info['margin']:.2f} "
                  f"kalan ~{(time.time()-t0)/(tr.step-s0)*(total-tr.step)/60:.0f} dk   ", end="")
    print(); tr.finish(); del model, tr; free(); return path

# ### 7a. Kısa ayar taraması
# Her gruptan sweep_per_group çiftle küçük modeller eğitilir. Seçim yalnızca doğrulama kümesine bakar, test kümesi kullanılmaz.

REF = reference_logps(pairs)
mini = [p for g in GROUPS for p in [p for p in pairs if p["group"] == g][:CFG["sweep_per_group"]]]
sweep_res = {"M0": val_res["M0"]}
ad_of = lambda c: f"tarama_lr{c[0]:g}_lam{c[1]:g}_nll{c[2]:g}"
acc = lambda r: np.mean([x["correct"] for x in r]) * 100
for c in CFG["sweep"]:
    sweep_res[ad_of(c)] = evaluate(ad_of(c), train_dpo(ad_of(c), mini, *c), val, "val")
    show(sweep_res)          # her ayardan sonra tabloyu göster, bitmesini beklemek gerekmez
for c in CFG["sweep"]:
    d = pd.read_csv(f"{OUT}/{ad_of(c)}/log.csv").tail(10)[["margin", "d_chosen", "pref_acc", "nll"]].mean()
    print(ad_of(c), " ", "  ".join(f"{k}={v:.2f}" for k, v in d.items()))
# nll_alpha > 1 olan ayar SFT'ye yakındır: yalnızca karşılaştırma için ölçülür, projede kullanılmaz.
best = max([c for c in CFG["sweep"] if c[2] <= 1], key=lambda c: acc(sweep_res[ad_of(c)]))
kazanc = acc(sweep_res[ad_of(best)]) - acc(sweep_res["M0"])
print(f"Seçilen ayar: {ad_of(best)}  (M0'a göre {kazanc:+.1f} puan)")
CONTINUE_ANYWAY = DEVAM_ET      # kazanç az olsa da sürdür
assert QUICK or CONTINUE_ANYWAY or kazanc >= CFG["min_gain"], "Kazanç 2 puanın altında, uzun eğitim başlatılmadı."

# ### 7b. Uzmanlar ve tüm veriyle eğitilen model

EXPERT = {"A": "M1", "B": "M2", "C": "M3"}
ADAPTERS = {"M0": None}
for g, m in EXPERT.items():
    ADAPTERS[m] = train_dpo(m, [p for p in pairs if p["group"] == g], *best)
ADAPTERS["M4"] = train_dpo("M4", pairs, *best)

# ## 8. Karar noktası: uzmanlar kendi konusunda işe yarıyor mu? (doğrulama kümesi)
# Uzmanlar M0'ı geçmiyorsa OPD'nin aktaracağı bir şey yoktur. O durumda önce DPO ayarlarını değiştir.
#
# "Yarıda kalan %" M0'a göre belirgin artmışsa DPO modeli bozmuştur: öğrenme oranını düşür ya da `dpop_lambda` değerini artır.

for m in ["M1", "M2", "M3", "M4"]: val_res[m] = evaluate(m, ADAPTERS[m], val, "val")
show(val_res)

own  = np.mean([r["correct"] for g, m in EXPERT.items() for r in val_res[m] if r["group"] == g]) * 100
base = np.mean([r["correct"] for r in val_res["M0"]]) * 100
print(f"Uzmanlar kendi konularında: {own:.1f}   M0: {base:.1f}   fark: {own-base:+.1f} puan")
if own - base >= 2: print("OPD'ye geçilebilir.")
else:
    print("Kazanç 2 puanın altında. Yine de OPD'ye geçmek için 1. bölümde DEVAM_ET = True yap.")
    assert QUICK or CONTINUE_ANYWAY, "Karar noktasında duruldu, yukarıdaki açıklamaya bak."

# ## 9. M5: uzmanları OPD ile birleştirme
# Her adımda:
# 1. Öğrenci her gruptan soruları kendisi çözer.
# 2. Sorunun grubundaki uzman aynı çözümü puanlar.
# 3. Öğrenci $KL(\text{öğrenci}\,\|\,\text{uzman})$ değerini token başına azaltır (reverse KL, tüm sözlük üzerinden).
#
# Öğrenci M0'dan başlar ve M4 ile aynı soruları görür. Doğru cevaplar OPD'de kullanılmaz, tek öğretici sinyal uzmanlardır.

def reverse_kl(head, hs, ht):
    def f(hs, ht):
        s = head(hs).float().log_softmax(-1)
        with torch.no_grad(): t = head(ht).float().log_softmax(-1)
        return (s.exp() * (s - t)).sum(-1)
    return chunked(f, hs, ht)

def train_opd(name, teachers):
    path = f"{OUT}/{name}"
    final = f"{path}/student"        # PEFT, adı "default" olmayan adaptörü alt klasöre yazar
    if os.path.exists(f"{path}/DONE"): print(name, "hazır"); return final
    set_seed(SEED); model = new_lora(load_base(), "student")
    for g, p in teachers.items(): model.load_adapter(p, adapter_name=g, is_trainable=False)
    model.set_adapter("student")
    pool = {}
    for g in GROUPS:
        qs = [prompt_ids(p["problem"]) for p in pairs if p["group"] == g]
        random.Random(SEED).shuffle(qs); pool[g] = qs
    total, B = CFG["opd_steps"], CFG["opd_per_group"]
    tr = Trainer(model, CFG["opd_lr"], total, path, "student")
    assert tr.params and all(".student." in n for n, p in model.named_parameters() if p.requires_grad)
    head = model.get_base_model().lm_head; t0, s0 = time.time(), tr.step
    while tr.step < total:
        set_seed(SEED + 1000 + tr.step)
        prompts = [pool[g][(tr.step * B + i) % len(pool[g])] for g in GROUPS for i in range(B)]
        # 1) öğrenci çözer
        roll = generate(model, prompts, CFG["opd_max_new_tokens"], sample=True, temperature=CFG["opd_temperature"])
        n_tok = sum(map(len, roll)); kl_sum, g_tok = defaultdict(float), defaultdict(int); model.train()
        for i0, g in enumerate(GROUPS):
            idx = sorted(range(i0 * B, (i0 + 1) * B), key=lambda j: len(prompts[j]) + len(roll[j]))
            for i in range(0, B, CFG["opd_micro"]):
                mb = idx[i:i + CFG["opd_micro"]]
                batch = make_batch([prompts[j] for j in mb], [roll[j] for j in mb])
                # 2) grubun uzmanı puanlar
                model.set_adapter(g)
                with torch.no_grad(): ht = hidden(model, *batch)
                # 3) öğrenci uzmana yaklaşır (backward sırasında öğrenci adaptörü etkin olmalı)
                model.set_adapter("student")
                kl = reverse_kl(head, hidden(model, *batch), ht).sum()
                tr.backward(kl / n_tok)
                kl_sum[g] += kl.item(); g_tok[g] += sum(len(roll[j]) for j in mb)
        log = {f"kl_{g}": kl_sum[g] / g_tok[g] for g in GROUPS}
        log.update(kl=sum(kl_sum.values()) / n_tok, uzunluk=n_tok / len(roll)); tr.update(log)
        print(f"\r{tr.step}/{total} KL {log['kl']:.5f} uzunluk {log['uzunluk']:.0f} "
              f"kalan ~{(time.time()-t0)/(tr.step-s0)*(total-tr.step)/60:.0f} dk   ", end="")
    print(); tr.finish(); del model, tr; free(); return final

ADAPTERS["M5"] = train_opd("M5", {g: ADAPTERS[m] for g, m in EXPERT.items()})

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for m in ["M1", "M2", "M3", "M4"]:
    d = pd.read_csv(f"{OUT}/{m}/log.csv"); ax[0].plot(d["step"], d["loss"].rolling(10, min_periods=1).mean(), label=m)
ax[0].set(title="DPO kaybı", xlabel="adım"); ax[0].legend()
d = pd.read_csv(f"{OUT}/M5/log.csv")
for g in GROUPS: ax[1].plot(d["step"], d[f"kl_{g}"].rolling(10, min_periods=1).mean(), label=GROUP_NAMES[g])
ax[1].set(title="OPD: öğrenci-uzman KL (token başına)", xlabel="adım"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/egitim.png", dpi=200); plt.close()

val_res["M5"] = evaluate("M5", ADAPTERS["M5"], val, "val")
show(val_res)

# ## 10. Test ölçümü
# Her aşamadan sonra sonuçlar bilgisayarına iner. Tarayıcı birden fazla dosya indirme izni isterse izin ver.
#
# **10a.** Önce en önemli soru: M5 testte M0'ı geçiyor mu? (~1 saat)

from scipy.stats import binomtest
import zipfile
all_test, test_res = test + math500, {}

def indir(ad, secim): pass      # Colab'da sonuçları indiriyordu, burada dosyalar zaten diskte

def olc(m):
    test_res[m] = evaluate(m, ADAPTERS[m], all_test, "test")
    indir("test_sonuclari", lambda p: p.startswith("eval_") or p.endswith(".csv") and "/" not in p)

ids_of = lambda rows, g=None: [r["id"] for r in rows if g is None or r["group"] == g]
def compare(a, b, ids, n_boot=5000):
    """a - b farkı (puan), eşleştirilmiş bootstrap aralığı ve kesin McNemar p-değeri."""
    A, B = [{r["id"]: r["correct"] for r in test_res[m]} for m in (a, b)]
    d = np.array([float(A[i]) - float(B[i]) for i in ids])
    boot = np.random.default_rng(SEED).choice(d, (n_boot, len(d))).mean(1) * 100
    win, lose = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(win, win + lose).pvalue if win + lose else 1.0
    return {"fark": d.mean() * 100, "alt": np.percentile(boot, 2.5), "üst": np.percentile(boot, 97.5), "McNemar p": p, "n": len(d)}

def karsilastir(ciftler, uzman=False):
    c = {f"{a} - {b} ({ad})": compare(a, b, ids_of(rows)) for a, b in ciftler for ad, rows in [("test", test), ("MATH-500", math500)]}
    if uzman: c.update({f"{m} - M0 (yalnız {GROUP_NAMES[g]})": compare(m, "M0", ids_of(test, g)) for g, m in EXPERT.items()})
    c = pd.DataFrame(c).T; display(c.round(3)); return c

for m in ["M0", "M5"]: olc(m)
show(test_res)
k = karsilastir([("M5", "M0")])
assert k["fark"].iloc[0] > 0, "M5 testte M0'ı geçmedi."

# **10b.** M4b: tüm veri, adım başına 48 çift, 125 adım (~2,5 saat eğitim + test)

eski = CFG["dpo_accum"]
CFG["dpo_accum"] = 48 // CFG["dpo_micro"]
ADAPTERS["M4b"] = train_dpo("M4b", pairs, *best)
CFG["dpo_accum"] = eski
indir("M4b_model", lambda p: p.startswith("M4b"))
val_res["M4b"] = evaluate("M4b", ADAPTERS["M4b"], val, "val")
show(val_res)
olc("M4b")
show(test_res)
karsilastir([("M5", "M0"), ("M4b", "M0"), ("M5", "M4b")]);

# **10c.** Kalan modeller ve son tablolar

for m in ["M1", "M2", "M3", "M4"]: olc(m)
sira = ["M0", "M1", "M2", "M3", "M4", "M4b", "M5"]
tablo = pd.DataFrame({m: acc_row(test_res[m]) for m in sira}).T
p = tablo["Toplam"] / 100; tablo["Toplam ±%95"] = 196 * np.sqrt(p * (1 - p) / len(test))
tablo = tablo.round(1); tablo.to_csv(f"{OUT}/test_sonuclari.csv"); display(tablo)
karsilastir([("M4", "M0"), ("M4b", "M0"), ("M5", "M0"), ("M5", "M4"), ("M5", "M4b")], uzman=True).to_csv(f"{OUT}/karsilastirmalar.csv")
indir("test_sonuclari", lambda p: p.startswith("eval_") or p.endswith(".csv") and "/" not in p)

# ## 11. Aynı deney, düz DPO ile (lr = 2e-5)
# İkinci karşılaştırma: ana sonuçlar RPO ile olanlardır, seçim bu bölüme göre değiştirilmez.

# Düz DPO ile aynı deney (lr=2e-5, ceza yok, NLL yok). Biten aşamaları atlar.
AYAR = (2e-5, 0.0, 0.0)
UZMAN_D = {"A": "M1d", "B": "M2d", "C": "M3d"}

def bitir(m):
    """Modeli indirir, doğrulamada ölçer, tabloyu gösterir."""
    indir(f"duz_{m}", lambda p: p.startswith(m + "/"))
    val_res[m] = evaluate(m, ADAPTERS[m], val, "val"); show(val_res)

for g, m in UZMAN_D.items():
    ADAPTERS[m] = train_dpo(m, [p for p in pairs if p["group"] == g], *AYAR); bitir(m)

ADAPTERS["M5d"] = train_opd("M5d", {g: ADAPTERS[m] for g, m in UZMAN_D.items()}); bitir("M5d")

eski = CFG["dpo_accum"]; CFG["dpo_accum"] = 48 // CFG["dpo_micro"]      # M4b gibi: 6000 çift, 125 adım
try: ADAPTERS["M4d"] = train_dpo("M4d", pairs, *AYAR)
finally: CFG["dpo_accum"] = eski
bitir("M4d")

for m in ["M0", "M5", "M4b", "M5d", "M4d", "M1d", "M2d", "M3d"]: olc(m)
show({m: test_res[m] for m in ["M0", "M1d", "M2d", "M3d", "M4d", "M5d", "M4b", "M5"]})
k = karsilastir([("M4d", "M0"), ("M5d", "M0"), ("M5d", "M4d"), ("M5", "M5d")])
k2 = pd.DataFrame({f"{m} - M0 (yalnız {GROUP_NAMES[g]})": compare(m, "M0", ids_of(test, g)) for g, m in UZMAN_D.items()}).T
display(k2.round(3)); pd.concat([k, k2]).to_csv(f"{OUT}/karsilastirmalar_duz_dpo.csv")
indir("test_sonuclari", lambda p: p.startswith("eval_") or p.endswith(".csv") and "/" not in p)
