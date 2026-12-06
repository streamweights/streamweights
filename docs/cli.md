---
description: Every spill command with its real --help output, in the order you use them: build, example, run, distill, tune, eval, export, models, adapters, runs, status, tail, resume, doctor, check.
---

# Commands

Generated from the real `--help` output by `scripts/make_cli_docs.py`; `tests/test_docs.py` fails if it is out of date. Commands are in the order you use them.

```
Usage: spill [OPTIONS] COMMAND [ARGS]...

  Build a small model for your task, on hardware you control.

Options:
  --help  Show this message and exit.

Commands:
  init      Start a project from a CSV or JSONL of examples
  plan      Show what a build will do, before it does it
  build     Build your model from a folder: distill, tune, eval
  report    Show a project's latest (or a named) run report
  compare   Compare runs; rank only when that is honest
  example   Create a ready-to-run example folder
  run       Run a JSONL of prompts through a model
  distill   Collect a big model's answers to learn from
  tune      Train a LoRA adapter on your data
  eval      Score models on your eval set, one table
  evaluate  Re-evaluate a run on its validation rows, as a record
  export    Merge an adapter into its base; GGUF and Ollama
  test      Score a run on the final test split, as a record
  bundle    Make, check or install an offline project bundle
  move      Hand a project to another folder or s3:// location
  models    List the models spill knows and what they need
  adapters  List your trained adapters
  runs      List past runs
  status    Show jobs: progress, tokens/s, ETA
  tail      Follow the results of the latest job
  resume    Continue an interrupted job or build
  doctor    Check this machine and what it can run overnight
  check     Validate a JSONL file, with line-numbered errors

  Example: spill example banking77 --quick && spill build banking77-quick
```

## spill build

```
Usage: spill build [OPTIONS] {folder}

  Build your own model from a folder: distill, tune, eval, one table. Runs on
  MLX on Apple silicon and on PyTorch (CPU or CUDA) everywhere else. A folder
  made by `spill init` (it has streamweights.toml) builds a run; a folder with
  evals.jsonl builds as before.

Arguments:
  folder <str>  a folder with evals.jsonl and train.jsonl and/or prompts.jsonl
                [required]

Options:
  --student <str>        the small model to build on (default: chosen from
                         this machine: qwen2.5:7b on Apple silicon,
                         qwen2.5:0.5b on a CPU)
  --teacher <str>        the big model that answers prompts.jsonl (default:
                         llama3.3:70b on Apple silicon; on a CPU the largest
                         whose distill estimate is under 12 h)
  --judge <str>          project folders, open-ended output: the model that
                         scores outputs against the rubric (a tag, a Hugging
                         Face repo, `recommended`, or `none`)
  --distill-loss <str>   project folders with a teacher: kl | ce | mix
                         (default: mix when the teacher and student share a
                         tokenizer, otherwise ce)
  --kd-temp <float>      project folders: temperature of the kl loss (default
                         1)
  --kd-alpha <float>     project folders, mix: weight of the kl term (default
                         0.5)
  --deadline <str>       project folders: a duration (2h) or timestamp; builds
                         only if the project as configured is estimated to
                         fit, and never lowers a setting to make it fit
  --kd-topk <int>        project folders: top-k log-probs the teacher keeps
                         per token (default 20)
  --compare <list[str]>  add this model's score to the table (repeatable)
  --base <str>           train the adapter on this (big) model itself instead
                         of the student
  --weight-own <float>   with both train.jsonl and prompts.jsonl: your answers
                         count this many times to the teacher's 1  [default:
                         2.0]
  --epochs <float>       passes over the training data (default 2)
  --notify <str>         POST a small JSON to this URL when done or stopped
  --quiet                one progress line per stage
  --state <str>          portable build state: a path, s3://, gs://, az://
                         (default: <folder>/.build/); the build continues from
                         it on any supported machine and engine
  --engine <str>         mlx | torch-cpu | torch-cuda (default: chosen from
                         the hardware)
  --headless             JSON-lines events on stdout, exit 75 when preempted
                         (automatic when stdout is not a terminal)
  --config <path>        run the invocation stored in this job.json
  --emit-config <path>   write this invocation to job.json and exit
  --table                print the table of a finished or stopped build from
                         its state (which engine, machine and OS made each
                         stage) and exit
  --reference <str>      with --table: the state of an uninterrupted build,
                         for a reference column
  --new-run              project folders: build again as a new run even if a
                         run already has these exact inputs
  --help                 Show this message and exit.

  Example: spill build banking77-quick
```

## spill example

```
Usage: spill example [OPTIONS] [name]

  Create ./<name>/ with ready files (an exam, homework, and the prompt for
  untrained models).

Arguments:
  name <str>  which example (banking77, snips, dolly-qa, relay)  [default:
              banking77]

Options:
  --quick  the under-an-hour variant: 100 evals, 500 train rows, student
           qwen2.5:0.5b
  --tiny   the CI-sized variant: 20 evals, 100 train rows over 10 intents,
           student qwen2.5:0.5b
  --force  write into a folder that already exists
  --help   Show this message and exit.

  Example: spill example banking77 --quick
```

## spill run

```
Usage: spill run [OPTIONS] {model} {input_jsonl}

  Run a JSONL of prompts (or `sample`) through a model, a curated tag or any
  HF repo id.

Arguments:
  model <str>        curated tag (llama3.3:70b), HF repo id (org/name[@rev]),
                     optionally +<adapter> (local dir or HF repo)  [required]
  input_jsonl <str>  prompts JSONL (plain, OpenAI batch or chat rows), or
                     `sample`  [required]

Options:
  --quant <str>         8bit|4bit (mlx) or Q8_0|Q4_K_M (gguf); bf16 is the
                        default
  --out <path>          also copy results.jsonl here
  --context <int>       context window in tokens  [default: 4096]
  --quiet               one progress line, no live slot block
  --notify <str>        POST a small JSON to this URL when done
  --logprobs <int>      per-token top-K log-probs, K up to 64
  --state <str>         portable job state: a path, s3://, gs://, az://
                        (resumes from the latest checkpoint there)
  --weights <str>       stage the model from this location instead of Hugging
                        Face
  --engine <str>        mlx | torch-cpu | torch-cuda (default: chosen from the
                        hardware)
  --headless            JSON-lines events on stdout, exit 75 when preempted
                        (automatic when stdout is not a terminal)
  --config <path>       run the invocation stored in this job.json
  --emit-config <path>  write this invocation to job.json and exit
  --help                Show this message and exit.

  Example: spill run qwen2.5:0.5b sample
```

## spill distill

```
Usage: spill distill [OPTIONS] {teacher} {input_jsonl}

  Collect a big model's answers to learn from: completions plus per-token
  top-k log-probs, or its log-probs over targets you supply (--score).

Arguments:
  teacher <str>      teacher model: tag or HF repo id (optionally +adapter)
                     [required]
  input_jsonl <str>  prompts (batch/chat JSONL), or with --score chat rows
                     that end with an assistant target  [required]

Options:
  --score               teacher-forced: score the given assistant targets,
                        prefill only, no sampling
  --logprobs <int>      top-K per token, K up to 64  [default: 32]
  --quant <str>         8bit | 4bit; bf16 is the default
  --out <path>          distillation JSONL (default runs/<id>/distill.jsonl)
  --context <int>       context window in tokens  [default: 4096]
  --quiet               one progress line, no live slot block
  --notify <str>        POST a small JSON to this URL when done
  --state <str>         portable job state: a path, s3://, gs://, az://
                        (resumes from the latest checkpoint there)
  --weights <str>       stage the model from this location instead of Hugging
                        Face
  --engine <str>        mlx | torch-cpu | torch-cuda (default: chosen from the
                        hardware)
  --headless            JSON-lines events on stdout, exit 75 when preempted
                        (automatic when stdout is not a terminal)
  --config <path>       run the invocation stored in this job.json
  --emit-config <path>  write this invocation to job.json and exit
  --help                Show this message and exit.

  Example: spill distill qwen2.5:0.5b sample
```

## spill tune

```
Usage: spill tune [OPTIONS] {model} {train_jsonl}

  Train a LoRA adapter on your data against the full-precision base.

Arguments:
  model <str>         base model: tag, Hugging Face repo id, or a local
                      safetensors directory  [required]
  train_jsonl <path>  training JSONL: {prompt, answer} rows, or OpenAI chat
                      rows (messages)  [required]

Options:
  --name <str>          adapter name (see: spill adapters)  [required]
  --rank <int>          LoRA rank  [default: 16]
  --lr <float>          learning rate  [default: 0.0001]
  --steps <int>         optimizer steps (default: --epochs of the data)
  --epochs <float>      passes over the data  [default: 1.0]
  --batch <int>         micro-batch (default: 4 resident, sized from the
                        memory budget when streamed)
  --grad-accum <int>    micro-batches per optimizer step  [default: 1]
  --max-seq <int>       token cap per example; whole exchanges are dropped
                        from the left  [default: 2048]
  --targets <str>       comma-separated modules to adapt, e.g. q_proj,v_proj
                        (default: every linear)
  --path <str>          auto | resident | streamed  [default: auto]
  --overwrite           replace an existing adapter
  --quiet               a progress line every 10 steps
  --notify <str>        POST a small JSON to this URL when done
  --state <str>         portable job state: a path, s3://, gs://, az://
                        (resumes from the latest checkpoint there)
  --weights <str>       stage the model from this location instead of Hugging
                        Face
  --engine <str>        mlx | torch-cpu | torch-cuda (default: chosen from the
                        hardware)
  --headless            JSON-lines events on stdout, exit 75 when preempted
                        (automatic when stdout is not a terminal)
  --config <path>       run the invocation stored in this job.json
  --emit-config <path>  write this invocation to job.json and exit
  --distill-loss <str>  kl | ce | mix: how to learn from a teacher's log-probs
                        (default: mix when the file has them and the
                        tokenizers match, otherwise ce)
  --kd-temp <float>     temperature of the kl loss  [default: 1.0]
  --kd-alpha <float>    mix: weight of the kl term (the rest is cross-entropy)
                        [default: 0.5]
  --help                Show this message and exit.

  Example: spill tune qwen2.5:0.5b banking77-quick/train.jsonl --name banking
```

## spill eval

```
Usage: spill eval [OPTIONS] {input_jsonl} [models]...

  Run the eval set against each model (reusing finished runs for this exact
  input), score it, and print one table plus the rows where the models
  disagree.

Arguments:
  input_jsonl <str>      eval JSONL: prompts plus an `expected` field per row
                         [required]
  models... <list[str]>  one or more models, each optionally +adapter;
                         omitted: every model with a run against this file's
                         hash

Options:
  --metric <str>        exact_match | contains | regex | json_field | judge |
                        script:<file.py>  [default: exact_match]
  --judge <str>         judge model (implies --metric judge)
  --rerun               ignore cached runs for this input hash
  --quant <str>         8bit | 4bit; bf16 is the default
  --context <int>       context window in tokens  [default: 4096]
  --quiet               one progress line, no live slot block
  --notify <str>        POST a small JSON to this URL when done
  --state <str>         portable job state: a path, s3://, gs://, az://
                        (resumes from the latest checkpoint there)
  --weights <str>       stage the model from this location instead of Hugging
                        Face
  --engine <str>        mlx | torch-cpu | torch-cuda (default: chosen from the
                        hardware)
  --headless            JSON-lines events on stdout, exit 75 when preempted
                        (automatic when stdout is not a terminal)
  --config <path>       run the invocation stored in this job.json
  --emit-config <path>  write this invocation to job.json and exit
  --help                Show this message and exit.

  Example: spill eval banking77-quick/evals.jsonl qwen2.5:0.5b
  qwen2.5:0.5b+banking
```

## spill export

```
Usage: spill export [OPTIONS] {model}

  Merge the adapter into the base: merged safetensors, optionally GGUF and
  Ollama. A project folder (from spill init) exports its latest run as a
  verified export record.

Arguments:
  model <str>  <base>+<adapter>, e.g. qwen2.5:7b+banking77  [required]

Options:
  --out <path>         directory for the merged model (default:
                       <data>/exports/<base>+<adapter>)
  --gguf <str>         also write a GGUF: bf16 | q8_0 | q4_k_m (bare --gguf:
                       q8_0)
  --ollama             run `ollama create` if ollama is installed (implies
                       --gguf)
  --name <str>         Ollama model name
  --run <str>          project folders: the run to export (default: the latest
                       completed run)
  --verify-rows <int>  project folders: validation rows the export is verified
                       on  [default: 8]
  --merge-dtype <str>  project folders: float32 | bf16, what the merged
                       weights are written as (default: see docs/formats.md)
  --help               Show this message and exit.

  Example: spill export qwen2.5:0.5b+banking --gguf
```

## spill models

```
Usage: spill models [OPTIONS]

  Curated tags: size, family, placement on this machine, disk needed,
  downloaded.

Options:
  --architectures  print the architecture support table
  --help           Show this message and exit.

  Example: spill models
```

## spill adapters

```
Usage: spill adapters [OPTIONS]

  List the LoRA adapters you have trained or added (PEFT or mlx-lm layout).

Options:
  --help  Show this message and exit.

  Example: spill adapters
```

## spill runs

```
Usage: spill runs [OPTIONS]

  List runs with model, quant, adapter, input hash, rows and status.

Options:
  --limit <int>  most recent N runs  [default: 20]
  --help         Show this message and exit.

  Example: spill runs
```

## spill status

```
Usage: spill status [OPTIONS]

  List jobs with progress, tokens/s, ETA.

Options:
  --help  Show this message and exit.

  Example: spill status
```

## spill tail

```
Usage: spill tail [OPTIONS] [job]

  Follow results.jsonl of the latest (or named) job.

Arguments:
  job <str>  job id (default: the latest job)

Options:
  --help  Show this message and exit.

  Example: spill tail
```

## spill resume

```
Usage: spill resume [OPTIONS] [job]

  Continue the latest or named job from its checkpoint; a folder continues its
  build.

Arguments:
  job <str>  job id or build folder (default: the latest job)

Options:
  --headless       JSON-lines events on stdout, exit 75 when preempted
  --weights <str>  stage the model from this location instead of Hugging Face
  --state <str>    portable state to continue from: a path, s3://, gs://,
                   az:// (a build folder kept its own)
  --engine <str>   mlx | torch-cpu | torch-cuda (default: the one this machine
                   would choose; any engine continues any engine's work)
  --notify <str>   POST a small JSON to this URL when a build is done or
                   stopped
  --help           Show this message and exit.

  Example: spill resume banking77-quick
```

## spill doctor

```
Usage: spill doctor [OPTIONS]

  One screen: chip, memory, disk, models, interrupted jobs, what runs
  overnight.

Options:
  --help  Show this message and exit.

  Example: spill doctor
```

## spill check

```
Usage: spill check [OPTIONS] {path}

  Validate a JSONL file; prints the first error with its line number.

Arguments:
  path <path>  a batch, chat, eval or distillation-target JSONL  [required]

Options:
  --help  Show this message and exit.

  Example: spill check banking77-quick/evals.jsonl
```
