# streamweights

**Build your own small model from a large one that doesn't fit on your machine.**

A 70B parameter model is 141 GB of RAM. Your laptop likely has less. streamweights streams the large model from disk, one layer at a time, so it can teach a small model your task and judge the result, on hardware you already own. Then you export the small model and run it anywhere.

Measured: [Llama 3.3 70B, unquantized, on a 48 GB MacBook Pro](docs/reports/002-phase1.md).

```
pip install git+https://github.com/streamweights/streamweights
spill example banking77 --tiny
spill init banking77-tiny/banking77.csv --input text --output label --project tickets
spill build tickets
spill export tickets
python tickets/exports/*/run_safetensors.py "Can I change my PIN at any ATM?"
```

```
change_pin
```

That run trained a 0.5B model on 84 training rows in 13 s on an M4 Pro, scored it on rows it never saw, and exported it ([full capture](docs/reports/data/020-readme-capture.json)). Needs Python 3.10 or newer, an Apple silicon Mac or a Linux machine, and about 23 GB free: a 0.93 GB download plus a 20 GB free-space reserve (`SPILL_MIN_FREE_GB`; the capture ran with `SPILL_MIN_FREE_GB=2`, not the default). With your own examples in a CSV, the commands are the same.

## Your own task

Put examples in a CSV: what goes in, and what you want out. These rows show the shape only; a usable file needs many more.

```
text,label
"Can I change my PIN at any ATM?",change_pin
"My card has not arrived yet",card_arrival
```

```
spill init my-tickets.csv --input text --output label --project my-tickets
spill build my-tickets
spill export my-tickets
```

The output can be a label, a JSON object, or free text. streamweights picks how to score it, and tells you. [Formats and scoring](docs/guides/turn-a-csv-of-examples-into-an-evaluated-model.md#your-own-data-in-detail).

## What the build tells you

Every build compares your model against the untrained model and a deliberately simple baseline, on held-out rows. If the simple approach wins, it says so. You find out whether fine-tuning beats a simpler approach before you rely on it. [Example reports](docs/reports/index.md); [how to check an exported model's quality](docs/reports/017-export-diagnosis.md).

## The large model

Name a large model and streamweights uses it in two roles, even when it is bigger than your memory:

- **Teacher.** It answers your prompts, and the small model learns from its answers and its token probabilities. This is how you build a model when you have questions but few labeled answers.
- **Judge.** It scores open-ended answers against a rubric, and compares two models in both orders. Its scores are one model's assessment, never accuracy.

Nothing is downloaded unless you name it or accept the model `spill plan` recommends. With labeled examples, no large model runs at all. [When a teacher is worth it](docs/guides/turn-a-csv-of-examples-into-an-evaluated-model.md#when-a-teacher-is-useful); [sample projects](docs/guides/turn-a-csv-of-examples-into-an-evaluated-model.md#sample-projects).

## Continue on another machine

Stop a build on one machine and finish it on another, Mac or Linux. Every push to this repo starts a build on Linux and finishes it on a Mac, and the reverse.

[![Relay workflow status: a build started on one OS and finished on the other, every push](https://github.com/streamweights/streamweights/actions/workflows/relay.yml/badge.svg)](https://github.com/streamweights/streamweights/actions/workflows/relay.yml)

[Step by step](docs/portability.md#continuing-on-another-machine-step-by-step), including moving a project through S3.

## Status

Verified on Apple silicon and Linux CPU with small models (0.5B student, 1.5B teacher and judge). NVIDIA is built but untested ([issue #1](https://github.com/streamweights/streamweights/issues/1)). An exported model can differ in quality from the trained one. The 70B teacher to 7B student run at full scale is next on [the plan](docs/plan.md); until it lands, the large-model path is proven at the engine level, not end to end. [Platforms and evidence](docs/linux.md#evidence-by-platform).

[Docs site](https://streamweights.github.io/streamweights/), [architecture](docs/architecture.md), [prior art](docs/prior-art.md), [reports](docs/reports/index.md). Feedback: [Discussions](https://github.com/streamweights/streamweights/discussions). Apache-2.0.
