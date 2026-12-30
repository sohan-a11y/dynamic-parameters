# Next: calling parts of a normal frozen model, converted while it streams in

A reading note from 30 December 2026. Nothing in it has been tested by us yet.

**The goal.** A small model does the thinking. Knowledge comes from big open models, normal (dense) ones too, and only the parts that a question needs are called. The server has about 12 GB of memory and little disk, so a big model can never be stored on it.

**What we already know.** Leaving out half of a normal 32 B model's neurons breaks facts ([5-batches](../5-batches#keeping-only-the-neurons-that-mattered-failed)). Models that are built in parts work ([6-only-what-is-needed](../6-only-what-is-needed)). Those need no conversion.

## Who is close

| Work | What it does with a normal model | Training needed | Limit |
|---|---|---|---|
| [TAP / APM](https://arxiv.org/abs/2608.13596) | Runs a 32 B or 70 B model on a few task examples, cuts out the most active layers, heads and neurons in the shape of a 3 B model, and blends that slice into the 3 B model with a very small weight. Average of 16 benchmarks: 56.6 to 62.4% (newest abstract) | none | tasks, not facts from memory; the authors don't stream the big model |
| [Knowledge Offloading](https://arxiv.org/abs/2605.29075) | Starts from a frozen model and splits it into a shared core and swappable knowledge modules | about 150 M tokens in one setting | about 12% of the parameters moved out; 3 B to 8 B models; topics fixed in advance |
| [ExpertWeaver](https://arxiv.org/abs/2602.15521) | Groups the neurons into experts by how they are used | none | with 25% left out, MMLU of Qwen2.5-7B falls from 74.2 to 61.6 |
| [Lex-Δ](https://doi.org/10.5281/zenodo.23641430) | Replaces the feed-forward layers by a word table, a linear part and a small rest | 49 M tokens | one 230 M model; 84 to 88% of the above-chance accuracy on SciQ is kept |
| [TurboSparse](https://arxiv.org/abs/2406.05955) | Continues training until about 90% of the feed-forward neurons are off for each word | about 150 B tokens | 64 GPUs |
| [Hierarchical memories](https://arxiv.org/abs/2510.02375) | A small model fetches parameter blocks for each question from a bank | 1.1 T tokens | the bank is trained, not taken from an existing model |
| [Memory Grafting](https://arxiv.org/abs/2605.20948) | A big frozen model fills a table offline that a small model reads | pre-training of the small model | stores results, not weights |

We found nobody who takes an existing normal model, converts it while it streams in, and lets a small model call the parts per question. That is a search result, not proof that nobody does it.

## Conversion without storage

Changing a model's file format while it streams in is solved. One [Kimi K3 converter](https://huggingface.co/Kuberwastaken/Kimi-K3-GGUF) handles a finished file of 1.42 TiB with about 32 GiB of working disk, one piece at a time. [LLMZIP](https://github.com/kaohaoyi/LLMZIP) describes writing no temporary files. So the same loop could carry a different change:

    Hugging Face ─► one piece in memory ─► change it ─► send it to our own Hugging Face page ─► drop it ─► next piece
    later, per question:   small model ─► asks for the parts it needs ─► reads only those from our page

What is not solved is which change keeps the facts. That is the research question.

## Plan

1. The method without training (TAP) with a 32 B donor and a small model, on the same 24 facts. If facts don't improve, stop there.
2. The method with a little training (Knowledge Offloading) on a small model and a free GPU.
3. Only then larger models.

How the papers were read: TAP, Knowledge Offloading and ExpertWeaver through excerpts of their text, Lex-Δ and Memory Grafting through their abstracts, the others through automatic summaries. Withdrawal notices could not be checked.
