# Configuration guide

All machine-specific values (model directories, datasets, endpoints, output
roots) live in **YAML files** — none are hardcoded in the Python sources.

## The two layers

```
configs/paths.yaml      ← the only file with machine-specific paths
configs/<stage>.yaml    # per-stage hyper-parameters, references ${paths.*}
```

`configs/paths.yaml` is the single place to adapt the repo to your machine.
Stage configs reference it through `${...}` placeholders, e.g.

```yaml
# configs/warmup.yaml (excerpt)
model_path: ${paths.models.student}
data_path: ${paths.data.manifest}
output_dir: ${paths.output_root}/stage1_warmup
lr: 1.0e-4
```

Placeholders resolve against `configs/paths.yaml` (which may itself chain
references — `${paths.data.manifest}` is derived from
`${paths.data.manifest_dir}`).

## Precedence

Lowest → highest:

1. built-in argparse defaults (schema documentation only)
2. stage YAML (`--config`, or the script's default config file)
3. `--set key=value` overrides (repeatable)
4. explicit CLI flags (e.g. `--lr 1e-5`)

## Usage patterns

```bash
# 1. pure config
python scripts/warmup.py

# 2. alternative config file
python scripts/warmup.py --config my_warmup.yaml

# 3. per-run tweaks without editing files
python scripts/warmup.py --set max_steps=1000 --set lora_rank=32

# 4. classic CLI flags still work (highest precedence)
python scripts/warmup.py --max_steps 1000 --dtype float16
```

## Keeping your real paths private

`configs/paths.yaml` ships with `/path/to/...` placeholders and is committed.
For personal machines use a local overlay that git ignores:

```bash
cp configs/paths.yaml configs/paths.local.yaml   # edit with your real paths
python scripts/warmup.py --config configs/warmup.yaml --set ...
```

`.gitignore` already excludes `configs/paths.local.yaml`, so real paths never
leak into commits.

## Adding a new option

1. Add the `parser.add_argument(...)` to the entry point's `build_parser()`
   (this defines the schema, type and help text).
2. Add the same key (snake_case of the flag) to the stage YAML with the
   tested default.
3. Nothing else — `parse_with_config` maps YAML keys onto argparse dests
   automatically, and unknown YAML keys are ignored so files can be shared
   between entry points.
