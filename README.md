# Exam project: Comparing Text Generation

**Individual project · Report: at most 3 pages · No submission before the exam: discuss the report and runnable code directly during the exam.**

Compare generation approaches and discuss their quality–diversity–speed trade-off. **Any model or technique is allowed.** The baselines are a starting point; no specific additional experiment or improvement over them is required.

## Run

From this folder, using Python 3.10+:

```bash

pip install -r requirements.txt
python run.py --quick
python evaluate.py --results results/quick
```

For final experiments: `python run.py`, then `python evaluate.py`. Change models/settings in `config.json`; use `--device mps`, `cuda` or `cpu` if needed. Models download on first use. Choose a fresh `--output` for another run. **Quick checks are not final results.**

## Two evaluations

| Task | Included evaluation data | Baselines | Results |
|---|---|---|---|
| Language modeling | 200 original OpenWebText documents | DistilGPT-2 and GPT-2 Small | Average loss and perplexity |
| Story generation | 40 Quest creative-writing prompts | SmolLM2-360M-Instruct: greedy, beam=3, nucleus p=0.9 | Quality, diversity, repetition, words and time |

Development data: 200 OWT documents and 10 separate story premises. Use these for tuning. Sources, revisions, transformations and hashes: `data/source_info.json`.

- **Perplexity:** Score original text with gold context; pool token losses, then exponentiate. Context 1024, stride 512. One score per model, unchanged by decoding. Compare only compatible tokenizers/protocols. OWT may overlap model pretraining.
- **Generation:** Same prompts, up to 256 new tokens, batch size 1, KV cache, EOS stopping, ten warmups. Three nucleus seeds; one run for deterministic methods. Timing includes tokenization/generation/decoding, excluding loading and evaluation. Include all extra computations for custom methods.

## Evaluate and write the report

Results: `lm_results.csv` and `generation_results.csv`. Stochastic metrics include SD across seed means. Repetition counts repeated word trigrams. Diversity compares trigram sets between seed outputs **for the same prompt**; a one-run method has no diversity estimate.

Fill `human_ratings.csv`: relevance and coherence, **1 (very poor) to 5 (excellent)**, for the same 30 prompts per method. Keep `private_key.json` away from raters. Rerun `evaluate.py` to include ratings; blank ratings remain blank.

Report the setup, datasets, metrics and hardware; show compact tables and three examples; explain benefits, costs and limitations. Inspect empty/unfinished stories and the fraction hitting the token limit. High diversity alone does not imply quality.

**Data note:** [Quest prompts](https://github.com/IlyaGusev/quest) are linked by the [min-p paper](https://arxiv.org/abs/2407.01082). We shorten 500-word instructions to a 150-word request; completion is not guaranteed by the token budget. This is a course adaptation, not an official AlpacaEval dataset or exact paper reproduction. Source license included. OWT: [dataset](https://huggingface.co/datasets/Skylion007/openwebtext).

Optional code checks: `python -m unittest test_project -v` (no downloads).
