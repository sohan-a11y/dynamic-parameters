# Borrowing neurons from normal models

A normal (dense) model has no experts. How many feed-forward neurons does one request need before the model says the same thing as with all of them?

**The test.** Text for 10 fact questions, 3 code tasks and 3 chats is fed through the model (693 words). At each word of the answer we compare the model's next word with the one the full model picks. "Same words" is the share where both are equal, averaged over the three kinds. Models that do not fit in memory are streamed from Hugging Face layer by layer (`huge.py`), so the 253 B model ran on a machine with 15 GB of memory.

## 1. Best possible choice

Every word of the question and answer brings the neurons with the largest effect; neurons that were brought stay. The choice looks at the true values, so it is an upper limit, not something a real fetcher could do. Missing neurons are set to their average.

| Neurons fetched | 1 B | 3 B | 8 B | 70 B | 253 B |
|---|---|---|---|---|---|
| about 22% | 22% same words | 37% | 36% | 59% | 69% |
| about 40% | 42% | 61% | 56% | 80% | 86% |
| about 71% | 67% | 82% | 82% | 92% | 96% |

Llama 3.2 1B and 3B, Llama 3.1 8B, Llama 3.3 70B, Nemotron Ultra 253B. Larger models need a smaller share.

## 2. A rough copy that chooses by itself

Keep a three-level copy of every neuron. It shows which neurons matter for this request, and it stands in for the ones that are not fetched. Only the important ones are fetched in full quality.

| Llama 3.3 70B, neurons fetched | Same words | Facts right, of 10 |
|---|---|---|
| none, rough copy only | 49% | 0 |
| 7% | 82% | 3 |
| 23% | 89% | 5 |
| 54% | 93% | 6 |
| all | 100% | 7 |

On Llama 3.1 8B the same rough copy with 23% gives 72%. A plain 3-bit copy of the whole feed-forward part, of about the same total size, gives 75%. So on small models this does not beat ordinary compression. On 70 B we have not made that comparison.

## 3. What did not work

- One choice for the whole question instead of one per word: 34% same words at 30% of the neurons (8 B).
- Setting missing neurons to zero, scoring by the gate only, or letting each word keep only its own neurons: worse.
- Choosing with a low-rank or gate-only copy: much worse than a 2-bit copy of gate and up projection.
- Knowing the answer in advance and choosing by gradient (`floor.py`, 1 B): still no small set of neurons that is enough.

## Always needed

Attention and the word tables can't be left out this way: 30% of an 8 B model, 20% of 70 B, 16% of the 253 B one.

## Known work

Choosing neurons per prompt: [GRIFFIN](https://arxiv.org/abs/2404.01365), [CoreInfer](https://arxiv.org/abs/2410.18311), [SelectInfer](https://arxiv.org/abs/2607.18081). Loading only predicted neurons from flash: [LLM in a flash](https://arxiv.org/abs/2312.11514). A low-bit copy in memory with better bits fetched for the important channels: [StrataFlux](https://arxiv.org/abs/2611.08363). Our tests add the trend up to 253 B and the setting where the weights stay on Hugging Face.

## Files

`lw.py` layer-by-layer tester, `huge.py` the sliced version for the largest models, `go.py`/`big.py` run them, `standin.py` straight-line stand-ins, `floor.py` the gradient test, `results/` every number above, `first-tests/` the first version inside llama.cpp.
