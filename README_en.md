English | [中文](README.md)

# NRC: Null Rejection Competition for symptom status extraction in Chinese clinical dialogues

Symptom status extraction asks, for every controlled-vocabulary symptom in a
clinical dialogue, whether it is absent (0), present (1), or of a status that
cannot be determined from the context (2), without assuming the symptom is
explicitly mentioned. This repository implements a three-stage pipeline whose
final stage is the **NRC decoder**: each detected span must beat an explicit
"no symptom" (null) option before it is emitted.

## The method

The pipeline processes each utterance in three stages:

1. **Mention detection** — a GlobalPointer NER head produces spans with a
   confidence r in (0, 1).
2. **Normalization** — controlled-vocabulary candidates are retrieved (BM25
   or a BGE dense index) and reranked by a BGE cross-encoder; the best
   candidate carries a confidence s.
3. **Status classification** — a context-window BERT classifier over the
   utterance plus the turns on either side (default: a 7-turn window) yields a
   3-class posterior p for the argmax status.

The NRC decoder replaces the usual "keep every detected mention" rule. For
each span, the best candidate's log-score sum `log r + log s + log p`
competes with the null option `log(1 - r)`; the candidate is rejected when
the null option wins. Because the per-stage layers are independent, beam
width 1 is exact ([pipeline/nrc.py](pipeline/nrc.py)). At dialogue level,
mentions of the same symptom are aggregated (default: max confidence) and an
emission gate keeps a symptom only when its confidence exceeds tau = 0.5.

| Quantity | Definition | Code |
|---|---|---|
| r | span confidence, sigmoid of the GlobalPointer span logit | `ner_predict()` in [pipeline/inference.py](pipeline/inference.py) |
| s | normalization confidence, softmax of the cross-encoder binary logits | `norm_predict()` in the same file |
| p | status posterior, softmax of the 3-class classifier logits | `clf_predict()` in the same file |
| competition rule | keep iff `log r + log s + log p >= log(1 - r)` | [pipeline/nrc.py](pipeline/nrc.py) |
| aggregation and tau gate | max-confidence / latest-mention / majority-vote / mean-probability | `aggregate_predictions()` in [utils/metrics.py](utils/metrics.py) |

All prompts (zero/few-shot/CoT, staged and three-stage LLM protocols, and the
fine-tuning template) live in the source: [llm/prompts.py](llm/prompts.py),
`llm/prompt_examples.py`, and [finetune/prepare_sft.py](finetune/prepare_sft.py).

## Repository layout

| Directory | Contents |
|---|---|
| `configs/` | dataset registry (`datasets.py`), model paths (`model_config.py`), `experiment.env.example` |
| `data/` | raw-data processing, split/context builders (`experiment.py`), leave-one-diagnosis-out protocol (`prepare_holdout.py`) |
| `datasets/` | raw corpus JSONs (`raw/` IMCS-V2, `raw_cmdd/` CMDD incl. converter), example split manifest, `verify_stats.py` |
| `embeddings/` | BGE dense encoder and cross-encoder reranker wrappers |
| `models/` | GlobalPointer NER, normalization retriever/reranker, status classifier (`ablation/` component variants), `sequence_baselines.py` (LSTM/RCNN/TextCNN), `official_imcs_sr_baselines.py` (BERT-MLC/BERT-MTL) |
| `pipeline/` | end-to-end inference: `inference.py` (produces r, s, p), `nrc.py` (NRC decoder) |
| `llm/` | prompted LLM baselines: zero/few-shot/CoT, staged and three-stage protocol, evaluation |
| `knse_baseline/` | KNSE reimplementation (knowledge construction, training, inference; see its README) |
| `finetune/` | QLoRA fine-tuned reference condition: SFT data builder, LLaMA-Factory configs, evaluation (see its README) |
| `experiments/` | drivers: `run.py` (main experiment), `run_nrc_ablation.py` (greedy vs NRC vs threshold with paired bootstrap), `run_classifier.py` (wide-context classifier study), `nrc_report.py`, `statistics.py`, `error_analysis.py` |
| `scripts/` | four runnable entry points, see `scripts/README.md` |
| `analysis/` | offline analyses over frozen candidate caches (see its README) |
| `utils/`, `visualization/` | metrics, logging; confusion matrices and case figures |

## Setup

Requirements: Linux, one or more CUDA GPUs (developed on 4 x 2080 Ti, 11 GB),
Python 3.10, then `pip install -r requirements.txt`.

1. Configure:

   ```bash
   cp configs/experiment.env.example configs/experiment.env   # GPUs, paths, API key
   ```

2. Download the pretrained encoders into `MODELS_BASE_DIR` (default
   `models_local/`); subdirectory names are overridable via env vars in
   `configs/model_config.py`:
   `bertwwmext_base_chinese/`, `medbert-base-wwm-chinese/`, `ehealth/`,
   `bge-base-zh/`, `bge-reranker-base/`.

3. Data. Register for the corpora and place the official JSON files under
   `datasets/`:

   - **IMCS-V2** (primary corpus): `datasets/raw/IMCS-V2_{train,dev,test}.json`
     from the IMCS shared task release. The 444-term controlled vocabulary
     `datasets/raw/mappings.json` is included. The official dev split is the
     final evaluation set; internal validation is a 15 % dialogue subsample of
     the deduplicated train split (seed 42).
   - **CMDD** (second corpus): raw dumps in `datasets/raw_cmdd/`, converted by
     `python datasets/raw_cmdd/convert_cmdd_to_v2_format.py`; the resulting
     `CMDD_{train,dev,test}.json` and 160-term `mappings.json` layout is
     included. Official dev/test serve as internal validation/final evaluation.

   Sanity check: `python datasets/verify_stats.py` (IMCS-V2) and
   `DATASET_PREFIX=CMDD_ DATA_DIR_RAW=datasets/raw_cmdd python datasets/verify_stats.py` (CMDD).

## Quick start

```bash
bash scripts/run_pipeline.sh demo    # main experiment, all backbones + baselines
bash scripts/run_nrc.sh demo         # greedy vs NRC with paired bootstrap
bash scripts/run_holdout.sh          # leave-one-diagnosis-out cross-validation
bash scripts/run_llm.sh              # prompted LLM baseline (needs an OpenAI-compatible endpoint)
```

`scripts/README.md` covers environment variables, the wide-context study
(9/11-turn windows) and per-seed protocols; every stage is also callable as a
plain module (`python -m data.experiment`, `python -m experiments.run`,
`python -m experiments.run_nrc_ablation`, ...). The default protocol uses
five seeds (42 to 46) for every trainable configuration; multi-seed
aggregation with outlier audit and bootstrap CIs is in
`python -m experiments.statistics`.

## Notes

- The emission gate tau (0.5) is fixed everywhere; the 7-turn context window
  and max-confidence aggregation are the defaults for the decoding
  comparison, while the main experiment selects the context window (1/3/5/7
  turns) and the aggregation rule on internal validation. `analysis/tau_sweep.py`
  reports sensitivity to tau, and the wide-window study is documented in
  `scripts/README.md`.
- Candidate caches for the offline analyses are produced once per seed by
  `experiments/run_nrc_ablation.py` (`--splits internal_val,official_dev`).
- Third-party corpora remain under their original licenses and terms of use;
  see the corpus registration pages for redistribution limits.
