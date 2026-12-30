# Only what is needed: 177 billion parameters, 5 billion of them here

Can a big model be used without calling all of it? With a normal model we failed: when half of its neurons are left out, facts break ([details](../5-batches#keeping-only-the-neurons-that-mattered-failed)). Models that are built in separate parts are different. [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) has 177 billion parameters:

| Part | Parameters | When it is fetched |
|---|---|---|
| Core (attention, routers, word list) | 5.0 B | once, stays here |
| 24,576 experts | 120.8 B | when the router picks them, 10 per word and layer |
| A lookup table with 320 million rows | 51.2 B | 16 rows per word, 1.4 KB. The words themselves say which rows |

[Watch it explained in under 2 minutes](../../docs/videos/only-what-is-needed.mp4).

    ../5-batches/build.sh && ./build.sh
    python3 ask.py "Who designed the Lotus Temple in Delhi?"
    python3 ask.py --version UD-Q2_K_XL "..."          # smaller, for about 11 GB of memory
    python3 ask.py --all "..."                         # every expert that the router asks for
    python3 ask.py --words 300 "Write a Python function that ..."

Needs Python with `requests` and `numpy`, and 24 GB of free disk by default (`--disk` sets how many GB of experts are kept).

## Results

2 CPU cores, no GPU, live from Hugging Face.

| | Memory | Right | Experts used | Fetched per question | Time per question |
|---|---|---|---|---|---|
| 24 new facts, 4-bit version | 15 GB | **23 of 24** | 9.3% | 1.7 GB | 25 s |
| 24 new facts, 2-bit version | 11 GB | 21 of 24 | 9.2% | 0.6 GB | 26 s |
| 15 hard facts, 4-bit version | 11 GB | 11 of 15 | 9.7% | 2.2 GB | 48 s |
| 6 Python programs run against tests, 2-bit version | 11 GB | **6 of 6** | 21.4% | 4.4 GB | 5.6 minutes |

For comparison, the same 24 facts: 4 B model alone 9, a 32 B or a 72 B model read completely 20, Qwen3-Next 80 B with fetched experts 22. The same 15 hard facts: 4 B alone 3, with two looks of a 32 B model 7.

- With the core, a short question uses about 16 of the 177 billion parameters, or 9%.
- Later questions reuse experts that are already here. The very first question fetched 4.0 GB in 46 s (4-bit), later ones 0.8 to 2.8 GB.
- With the cut, 9.2% of the experts were used on the first question, without it 23.5%. The two questions that were run both ways were right both ways.
- "11 GB" means that 4 GB of the machine's 15 GB were blocked. The 4-bit version gets slower there, because it has to read its own parts from disk again.
- Some of the timed runs shared the processor with other work, so read the times as rough.

The cut is the one from [3-expert-models](../3-expert-models): for each layer, the experts that carry 80% of the router's weight for the question, plus later ones that carry at least 10% of a word's weight.

**The same idea in an even larger model.** DeepSeek-V4.1-Flash keeps 196 billion parameters in two such tables. A word needs 48 rows, 12 KB of 196 GB. Reading 48 random rows from Hugging Face took 0.2 to 0.5 s after the first word. The model itself was not run.

## Known work

Streaming experts is not new. [moe-expert-streaming](https://github.com/tarekziade/moe-expert-streaming) runs this same model on a 32 GB Mac from its own disk. [Stream_Agent](https://github.com/Yato-Works/Stream_Agent) and [moe-workbench](https://github.com/brabema/moe-workbench) read weights over HTTP from Hugging Face. What this folder adds are measurements: how many right answers remain when experts and table rows come over the network and most experts are left out, on 2 CPU cores.

## Limits

- Slow: about one word a second, plus waiting for new experts.
- One model from one family, small test sets, x86 only.
- The model's [licence](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) is the Qwen Community License, not Apache. Read it before using the model in a product.

## Files

`engine.cpp` on top of llama.cpp, `live.py` fetching, `ask.py` one question, `tests/` the scripts as they were run, `results/` all answers and logs.
