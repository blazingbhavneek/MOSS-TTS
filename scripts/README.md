# Scripts

This directory contains scripts for inference, evaluation, and quantization of MOSS-TTS.

---

## Directory Structure

```
scripts/
├── infer.py                  # Run inference / generate audio samples
├── eval.py                   # Batch inference over a seed-tts-eval meta list
├── quant/
│   ├── quant_backbone.py     # GPTQ-quantize the LLM backbone
│   ├── quant_tokenizer.py    # Float16-quantize the audio tokenizer
│   └── merge_backbone.py     # Merge GPTQ backbone + MOSS extras into one repo
└── seed-tts-eval/            # Evaluation toolkit (WER + SIM)
    ├── data/                 # ← place downloaded test set & SIM checkpoint here
    ├── cal_wer.sh
    ├── cal_sim.sh
    └── ...
```

---

## Inference

`infer.py` generates audio for a set of hard-coded example texts (Chinese, English, pinyin, IPA) and saves `.wav` files to `inference_root/`.

```bash
python scripts/infer.py
```

A `requirements.txt` is provided in this directory with a known-working set of dependencies. Install it before running any scripts:

```bash
pip install -r scripts/requirements.txt
```

**Requirements:** a merged GPTQ repo at `blazingbhavneek/MOSS-TTS-GPTQ-Merged` and the audio tokenizer at `blazingbhavneek/MOSS-Audio-Tokenizer-FP16` (local paths or HuggingFace model IDs). Edit the `MERGED_PATH` and `AUDIO_TOK_PATH` constants at the top of the file to override.

---

## Evaluation

`eval.py` runs batch inference over a [seed-tts-eval](https://github.com/BytedanceSpeech/seed-tts-eval) meta list and writes synthesized `.wav` files to `eval_outputs/<lang>/`.

```bash
python scripts/eval.py
```

Edit `LANG`, `MERGED_PATH`, `AUDIO_TOK_PATH`, `EVAL_META`, and `EVAL_DATA_DIR` at the top of the file as needed.

### Downloading Evaluation Data

Place the seed-tts-eval test set and the WavLM speaker similarity checkpoint inside `scripts/seed-tts-eval/data/`:

| Asset | Source |
|---|---|
| Test set (EN + ZH audio & meta lists) | [Google Drive](https://drive.google.com/file/d/1GlSjVfSHkW3-leKKBlfrjuuTGqQ_xaLP/edit) |
| WavLM-large speaker verification checkpoint (`wavlm_large_finetune.pth`) | [Google Drive](https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view) |

After downloading, the layout should look like:

```
scripts/seed-tts-eval/data/
├── en/
│   ├── meta.lst
│   ├── non_para_reconstruct_meta.lst
│   └── wavs/
├── zh/
│   ├── meta.lst
│   ├── hardcase.lst
│   ├── non_para_reconstruct_meta.lst
│   └── wavs/
└── wavlm_large_finetune.pth
```

### Running Metrics

Install the evaluation dependencies (note the pinned jiwer version to avoid compatibility issues with newer releases):

```bash
pip3 install -r scripts/seed-tts-eval/requirements.txt
pip3 install "jiwer==2.3.0"
```

**Word Error Rate (WER)**

```bash
# English
bash scripts/seed-tts-eval/cal_wer.sh \
    scripts/seed-tts-eval/data/en/meta.lst \
    eval_outputs/en \
    en

# Mandarin
bash scripts/seed-tts-eval/cal_wer.sh \
    scripts/seed-tts-eval/data/zh/meta.lst \
    eval_outputs/zh \
    zh
```

**Speaker Similarity (SIM)**

```bash
# English
bash scripts/seed-tts-eval/cal_sim.sh \
    scripts/seed-tts-eval/data/en/meta.lst \
    eval_outputs/en \
    scripts/seed-tts-eval/data/wavlm_large_finetune.pth

# Mandarin
bash scripts/seed-tts-eval/cal_sim.sh \
    scripts/seed-tts-eval/data/zh/meta.lst \
    eval_outputs/zh \
    scripts/seed-tts-eval/data/wavlm_large_finetune.pth
```

Results are written alongside the synthesized audio as `wav_res_ref_text.wer` / `wav_res_ref_text.sim`.

---

## Quantization

Quantization is a two-step process: first quantize the LLM backbone, then merge the non-backbone weights back in. The audio tokenizer can be separately converted to float16.

All quantization scripts use [GPTQModel](https://github.com/ModelCloud/GPTQModel) as the quantization backend.

```bash
pip install gptqmodel
```

### Step 1 — Quantize the backbone

`quant_backbone.py` remaps MOSS-TTS weight names to standard Qwen3 names, then runs GPTQ quantization via GPTQModel.

```bash
python scripts/quant/quant_backbone.py \
    --model_path  /path/to/blazingbhavneek/MOSS-TTS \
    --output_path /path/to/MOSS-TTS-Backbone-GPTQ \
    --bits 4 \
    --group_size 128 \
    --calibration_dataset wikitext2 \
    --num_calibration_samples 1024 \
    --seq_len 512
```

| Argument | Default | Description |
|---|---|---|
| `--model_path` | *(required)* | Path to the original (fp32/bf16) MOSS-TTS repo |
| `--output_path` | *(required)* | Destination for the GPTQ backbone |
| `--staging_dir` | `<script_dir>/moss_qwen3_staging` | Cache for remapped fp16 shards; delete `.staging_complete` to redo |
| `--bits` | `4` | Quantization bit-width (2/3/4/8) |
| `--group_size` | `128` | GPTQ group size |
| `--desc_act` | `False` | Enable activation-order quantization |
| `--damp_percent` | `0.01` | GPTQ dampening factor |
| `--calibration_dataset` | `wikitext2` | `wikitext2`, `c4`, or path to a plain-text file |
| `--num_calibration_samples` | `1024` | Number of calibration sequences |
| `--seq_len` | `512` | Sequence length for calibration |

### Step 2 — Merge backbone with MOSS extras

`merge_backbone.py` copies the GPTQ backbone and injects the non-backbone tensors (`emb_ext`, `lm_heads`, `language_model.norm`) from the original repo, producing a single self-contained repo that `MossTTSDelayModel.from_pretrained()` can load directly.

```bash
python scripts/quant/merge_backbone.py \
    --moss_path   /path/to/blazingbhavneek/MOSS-TTS \
    --gptq_path   /path/to/MOSS-TTS-Backbone-GPTQ \
    --output_path /path/to/MOSS-TTS-GPTQ
```

### (Optional) Float16 audio tokenizer

`quant_tokenizer.py` converts the audio tokenizer to float16 (encoder/decoder) while keeping the vector quantizer in float32, then saves two safetensors shards.

```bash
python scripts/quant/quant_tokenizer.py \
    --model-path /path/to/blazingbhavneek/MOSS-Audio-Tokenizer
```

The quantized tokenizer is saved to `<parent>/<model-name>-FP16/` next to the source directory.
