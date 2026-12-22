# Data preparation

CoFE trains on single-page document images paired with questions and short
answers. Two input layouts are accepted by `detect_data_format()` in
`cofe/common.py`:

## 1. JSONL manifest

One sample per line:

```json
{"image_path": "/abs/path/page_0001.png",
 "messages": [{"role": "user", "content": [{"type": "image"},
              {"type": "text", "text": "Question: What is the invoice total?"}]}],
 "response": "$1,240.00"}
```

## 2. DocVQA-style parquet shards

Shards whose `image` column holds HF `Image` bytes plus `question` /
`answers` columns (DocVQA, InfographicVQA). Rows are converted to the same
`DualBranchSample(image_path, messages, response)` structure; page images are
materialised into a local cache via `--image_cache_dir` (content-addressed).

## Building the manifest

Set the raw parquet locations in `configs/config.yaml`
(`paths.data.raw_dirs`), then:

```bash
python scripts/prepare_dataset.py            # uses configs/config.yaml (prepare section)
```

This writes:

```
<data.manifest_dir>/
├── manifest.jsonl     # {image, question, dataset, questionId, gt_answer, think}
└── images/<dataset>/  # pre-resized page JPEGs (long side <= max_side)
```

`max_side` in `configs/config.yaml (prepare section)` should match the student's
training resolution (default 448 px).

## Stage-I overfit check

Before the full warm-up, run the mini warm-up on a small slice:

```bash
python scripts/warmup.py --set max_steps=100 --set n_samples=1000   # smoke run
```

It auto-subsamples `--n_samples` rows and verifies the dual-branch pipeline
end-to-end (data → forward → LoRA warm-up → save → reload in inference).
