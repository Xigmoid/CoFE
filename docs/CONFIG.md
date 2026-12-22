# Configuration guide

All machine-specific values (model directories, datasets, API endpoints,
output roots) and all hyper-parameters live in **one YAML file**:

```
configs/config.yaml
```

None of them are hardcoded in the Python sources — no filesystem paths,
no API endpoints, no credentials.

## Structure

The file is divided into sections; each entry point under `scripts/`
reads exactly one section (plus the shared ones):

| Section          | Used by                        | Contents                          |
|------------------|--------------------------------|-----------------------------------|
| `paths`          | all (shared)                   | model dirs, manifest, output root |
| `teacher`        | finetune / distill / teacher_logprobs (shared) | remote teacher API endpoint + credentials |
| `prepare`        | `scripts/prepare_dataset.py`   | raw data dirs, resize, limits     |
| `warmup`         | `scripts/warmup.py`            | Stage-I hyper-parameters          |
| `finetune`       | `scripts/finetune.py`          | Stage-II SFT + KL options         |
| `distill`        | `scripts/distill.py`           | on-policy distillation options    |
| `teacher_logprobs` | `scripts/build_teacher_logprobs.py` | offline teacher cache build |
| `inference`      | `scripts/run_inference.py`     | sampling sanity-check options     |

Section keys are exactly the `argparse` destination names of the matching
script, so `--help` remains the full schema documentation.

Values may reference other entries through `${...}` placeholders, which
resolve inside the same file:

```yaml
paths:
  manifest_dir: data/manifest
  manifest: ${paths.manifest_dir}/manifest.jsonl   # derived
  output_root: runs

warmup:
  model_path: ${paths.student_model}
  data_path: ${paths.manifest}
  output_dir: ${paths.output_root}/stage1_warmup
  lr: 1.0e-4
```

## Precedence

Lowest → highest:

1. built-in argparse defaults (schema documentation only)
2. the script's config section in `configs/config.yaml`
3. `--set key=value` overrides (repeatable)
4. explicit CLI flags (e.g. `--lr 1e-5`)

## Usage patterns

```bash
# 1. pure config
python scripts/warmup.py

# 2. alternative config file (same section layout)
python scripts/warmup.py --config my_config.yaml

# 3. per-run tweaks without editing files
python scripts/warmup.py --set max_steps=1000 --set lora_rank=32

# 4. smoke run (same script, tiny budget)
python scripts/warmup.py --set max_steps=8 --set n_samples=16

# 5. classic CLI flags still work (highest precedence)
python scripts/warmup.py --max_steps 1000 --dtype float16
```

## Keeping your real paths / endpoints private

`configs/config.yaml` ships with `/path/to/...` placeholders and a
`localhost` teacher endpoint, and is committed. For personal machines
use a local overlay that git ignores:

```bash
cp configs/config.yaml configs/config.local.yaml   # edit with real values
python scripts/warmup.py --config configs/config.local.yaml
```

`.gitignore` already excludes `configs/config.local.yaml`, so real paths
and API endpoints never leak into commits. The teacher API key may also
be left `null` in YAML and supplied through the `TEACHER_API_KEY` /
`OPENAI_API_KEY` environment variables instead.

## Adding a new option

1. Add the `parser.add_argument(...)` to the entry point's parser
   (this defines the schema, type and help text).
2. Add the same key (snake_case of the flag) to that script's section
   in `configs/config.yaml` with the tested default.
3. Nothing else — `parse_with_config(..., section=...)` maps YAML keys
   onto argparse dests automatically; unknown YAML keys are ignored so
   sections stay independent.
