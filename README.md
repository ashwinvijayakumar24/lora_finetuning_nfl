# LoRA Fine-Tuning on NFL Play-by-Play

[![CI](https://github.com/ashwinvijayakumar24/lora_finetuning_nfl/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinvijayakumar24/lora_finetuning_nfl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

I fine-tuned Llama 3.2 1B to read one NFL play description and return the fantasy
stat credits as JSON, using a LoRA layer and training loop I wrote from scratch.
LoRA trains a small set of added weights, called an adapter, and leaves the base
model frozen. I then compared the adapter with a regex, prompting, a frontier API
model, QLoRA, a full fine-tune and distillation, and served many adapters at once
on my own [inference engine](https://github.com/ashwinvijayakumar24/llm_inference_engine)
and [serving layer](https://github.com/ashwinvijayakumar24/llm_serving_layer).

```
in:   posteam: TB
      desc: (2:50) (Shotgun) 12-T.Brady pass short left to 13-M.Evans to TB 46
            for 14 yards (20-K.Sheffield; 22-K.Neal).
out:  {"nullified": false, "credits": [
        {"player": "T.Brady", "stat": "pass_yds", "value": 14},
        {"player": "M.Evans", "stat": "rec", "value": 1},
        {"player": "M.Evans", "stat": "rec_yds", "value": 14}]}
```

Labels come from the official stats in [nflverse](https://github.com/nflverse/nflverse-data),
so a play counts as correct only if every credit matches exactly. No LLM judges
the answers. The model trained on 294,016 plays from 2015 to 2022 and was tested on 2024.

## Results

| Question | Result | Plays | Evidence |
|---|---|---|---|
| Does fine-tuning beat prompting the same 1B model? | Yes: 99.54% correct, against 0% zero-shot and 17% with 8 examples | 37,859, 1,014 and 108 | [test](results/test/r5_full/result.json), [pilot](docs/benchmarks/p3-local-pilot.md) |
| Does it beat a regex I wrote in a day? | No: 99.54% against 99.79%. A redesigned output format reached 99.73% | 37,859 | [comparison](docs/benchmarks/t3b-test.md) |
| How does it compare with gpt-5.5? | Slightly more accurate, 98.53% against 97.96%, and far cheaper to run. See [below](#the-gpt-55-comparison) | 2,795 | [T2](docs/benchmarks/t2-frontier.md) |
| LoRA, QLoRA or a full fine-tune? | 98.5%, 98.1% and 97.4%, one run each | 2,795 | [report](REPORT.md#qlora-full-fine-tuning-and-forgetting-t4-t5-t7) |
| Does training on a frontier model's labels work as well? | No: 1 to 3 points worse than official labels | 2,795 | [T6](docs/benchmarks/t6-distillation.md) |
| Can one GPU serve many adapters? | Yes: throughput drops 2 to 4% from 1 to 256 adapters | 512 requests | [P5b](docs/benchmarks/p5b-cuda.md) |
| Is my serving stack competitive with vLLM? | No: vLLM is 8 to 11 times faster | 512 requests | [L7](docs/phases/L7.md) |

The 2,795-play set is a subset of the test season: 18 whole games, plus extra rare
plays so that each play type has about 100 examples. Scores on it are therefore
lower than on the full season.

### The gpt-5.5 comparison

On those 2,795 plays the adapter got 2,754 right and gpt-5.5 got 2,738. The paired
difference is 0.57 points, with a 95% interval of 0.17 to 1.00.

- **Where it comes from.** The two disagree on 36 plays, and the adapter wins 26 of
  them. Twelve of those are penalty plays, where official yardage can stop at the
  spot of the foul. The adapter saw that rule in its training labels; gpt-5.5's
  prompt never stated it. Without penalty plays of this kind, the difference is too
  small to call. gpt-5.5 is better on laterals.
- **What gpt-5.5 was given.** Eight fixed examples and low reasoning effort, in a
  single run. I did not tune its prompt.
- **Cost.** gpt-5.5 cost a measured $6.40 per 1,000 plays. The adapter costs about
  $0.04, or 1/170th, assuming an A100 rented at $2 an hour. Training is not included.

### What else I learned

- **More data mattered; LoRA settings did not.** 21 runs that varied rank, scale,
  target layers, dropout, learning rate and prompt all scored between 97.5% and
  97.9%. Going from 1,000 to 294,016 plays moved accuracy from 84.6% to 98.5%
  ([sweep](docs/benchmarks/p3-sweep.md)).
- **The remaining errors are about field position.** On some fumbles and penalties
  the official yards differ from the number in the text. Having the model output
  field spots, and computing yards in code, took penalty plays from 93.5% to 100%
  but did not fix fumbles ([T3b](docs/benchmarks/t3b-test.md)).
- **Filtering a teacher's labels removed the plays that mattered.** Keeping only
  consistent labels raised their accuracy from 97.5% to 99.2%, but dropped 40% of
  laterals and 16% of fumbles against 4% of normal plays
  ([T6](docs/benchmarks/t6-distillation.md)).
- **An overall accuracy threshold is a weak release check.** A deliberately broken
  adapter passed a 95% floor. A check on each play type caught drops of 8 to 12
  points and refused it ([demo](docs/phases/P6-gate-demo.md)).

## How it works

```mermaid
flowchart LR
    D[nflverse plays<br/>and official stats] --> G[Labels, play types,<br/>splits by season]
    G --> T[LoRA training loop]
    T --> E[Eval harness<br/>exact match per play type]
    B[Regex, prompting,<br/>gpt-5.5] --> E
    E --> R[Adapter registry<br/>release check, rollback]
    R --> S[Multi-adapter serving<br/>on my engine]
```

I wrote the LoRA layer, training loop, eval harness, registry and multi-adapter
kernels. Hugging Face PEFT is the reference the LoRA layer is tested against, and
vLLM loads the exported adapters unchanged. Confidence intervals resample whole
games, because plays within a game are correlated. Pass conditions were written in
the [plan](PRD.md) or a phase doc before the GPU runs, and the ones that failed are reported.

| Path | Contents |
|---|---|
| [`playparse/data`](playparse/data), [`ffscore`](playparse/ffscore) | Labels, splits, output schema, fantasy scorer |
| [`playparse/lora`](playparse/lora), [`train`](playparse/train) | LoRA layer, PEFT-format files, training loop |
| [`playparse/eval`](playparse/eval), [`distill`](playparse/distill) | Harness, baselines, teacher labeling and filter |
| [`playparse/serving`](playparse/serving), [`registry`](playparse/registry) | Adapter pool, batched kernels, release check |
| [`configs`](configs), [`scripts`](scripts) | Training recipes, benchmarks, Slurm jobs |
| [`results`](results) | Raw predictions and measurements |

## Try it

The tests need no GPU or weights. The serving tests expect the two sibling repos
next to this one.

```bash
git clone https://github.com/ashwinvijayakumar24/llm_inference_engine.git
git clone --recurse-submodules https://github.com/ashwinvijayakumar24/llm_serving_layer.git
git clone https://github.com/ashwinvijayakumar24/lora_finetuning_nfl.git
cd lora_finetuning_nfl
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

pytest -q                        # about a minute
python scripts/t2_compare.py     # recompute the gpt-5.5 comparison from saved predictions
python -m playparse.eval.run --rung r0 --data tests/fixtures/eval_mini.jsonl --out /tmp/r0_mini
```

The last command scores the regex on 24 sample plays. Building the full dataset,
training and scoring an adapter are covered in the [report](REPORT.md#setup); those
need the nflverse download, the gated Llama weights and an NVIDIA GPU.

There are 757 fast tests. 34 of them need the Llama tokenizer or config and skip
without it. Another 52 need the real model, the full data or a GPU, and run only on request.

## Limits

- It handles one task and one text format, and there a regex is still more accurate.
  I expect the model to cope better with a new format, but I have not tested that.
- Most training configurations ran once, so small differences are not findings.
- The trained adapters are not in the repo. Their predictions are.
- The check for lost general knowledge is weak: the base model scores only 31% on
  the 1,000 MMLU questions I used, where guessing gives 25%.

## Documentation

| Document | What it covers |
|---|---|
| [Report](REPORT.md) | Every experiment, table and method |
| [Benchmarks](docs/BENCHMARKS.md) | Each run, with hardware and result files |
| [Issues](docs/ISSUES.md) | Bugs found, including ones that failed silently |
| [Phase log](docs/phases/README.md) | The build, step by step |

## License

The code is [MIT](LICENSE). Other material keeps its own terms: nflverse data
([CC BY 4.0](https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md)), including
the plays and labels in `tests/fixtures` and `results`; the
[MMLU](https://huggingface.co/datasets/cais/mmlu) questions in `data/mmlu_1k.jsonl`
(MIT); and Llama 3.2, whose weights are not included, under Meta's Llama 3.2 license.
