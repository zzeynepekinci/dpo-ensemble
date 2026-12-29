# Konu Uzmanı DPO Modellerinin On-Policy Distillation ile Birleştirilmesi

Kolektif Öğrenme dersi dönem projesi, Yıldız Teknik Üniversitesi.

**Soru:** Aynı preference verisiyle, konu uzmanlarını OPD ile birleştirmek, verinin tamamıyla tek model eğitmekten daha mı başarılı?

## Yöntem
1. Qwen2.5-1.5B-Instruct (M0), NuminaMath-1.5 sorularını dörder kez çözer.
2. Son cevabı doğru olan çözüm *chosen*, yanlış olan *rejected* olur: konu başına 2.000, toplam 6.000 çift.
3. Cebir, geometri ve sayılar teorisi + kombinatorik için birer uzman, ayrıca tüm veriyle bir tek model eğitilir.
4. Uzmanlar OPD ile birleştirilir: öğrenci soruyu çözer, konunun uzmanı token token puanlar, öğrenci uzmana yaklaşır (reverse KL).

Deney iki kayıpla yapılmıştır: standart DPO ve RPO (DPO + NLL terimi).

## Test sonuçları (1.500 soru, doğruluk %)

| Model | DPO | RPO |
|---|---:|---:|
| Başlangıç (M0) | 43,3 | 43,3 |
| Cebir uzmanı | 47,7 | 47,0 |
| Geometri uzmanı | 47,8 | 47,0 |
| Sayılar uzmanı | 46,7 | 47,3 |
| Tek model | 47,5 | 44,7 |
| OPD birleşik model | 47,2 | 46,5 |

Birleşik model iki kayıpta da başlangıcı geçmiştir. OPD'nin tek modele tutarlı bir üstünlüğü görülmemiştir.

## Koddaki model adları

| Ad | Model |
|---|---|
| M0 | Başlangıç modeli |
| M1, M2, M3 | RPO uzmanları (cebir, geometri, sayılar) |
| M4b | RPO tek model |
| M5 | RPO, OPD birleşik model |
| M1d, M2d, M3d | DPO uzmanları (cebir, geometri, sayılar) |
| M4d | DPO tek model |
| M5d | DPO, OPD birleşik model |

## Dosyalar
- `dpo_ensemble.py`: bütün deney (veri, çift üretimi, DPO/RPO, OPD, test)
- `notebook.ipynb`: çalıştırılan Colab notebook'u ve çıktıları
- `sonuclar/`: modellerin test cevapları ve sonuç tabloları
- `requirements.txt`: gerekli paketler

## Çalıştırma
NVIDIA GPU gerekir.

```bash
pip install -r requirements.txt
python dpo_ensemble.py --quick   # kısa kod denemesi
python dpo_ensemble.py           # bütün deney
```

Çift üretimi A40'ta yaklaşık 12 saat, eğitim ve testler T4'te bir günden uzun sürmüştür. Kesilirse aynı komut kaldığı yerden devam eder.

## Kaynaklar
- Veri: [NuminaMath-1.5](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
- Model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- DPO ([2305.18290](https://arxiv.org/abs/2305.18290)), RPO ([2404.19733](https://arxiv.org/abs/2404.19733)), OPD ([2306.13649](https://arxiv.org/abs/2306.13649))
