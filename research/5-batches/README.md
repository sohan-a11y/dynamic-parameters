# A big normal model, a few billion parameters at a time

The big model is never here as a whole. Its layers arrive from Hugging Face in batches. Each batch is used, its in-between results are stored, and its parameters are dropped before the next one is needed. A 4 B model stays: it writes, and the big one checks. [Watch it explained in under 2 minutes](../../docs/videos/one-batch-at-a-time.mp4).

    ./build.sh
    python3 ask.py q32 "What was the sword of Charlemagne called?"      # q8, q14, q32, q72
    python3 ask.py q32 "..." 1.5                                        # at most 1.5 GB of the big model at a time

    small AI (4 B, always here)   writes ahead ──┐
                                                 ▼
    Hugging Face ─► batch 1 ─► batch 2 ─► … ─► last batch     every question and every guessed word rides on the same pass
                     used, dropped    │
                                      └─ stored in between: about 26 MB per 100 words with the 32 B model
                                                 ▼
    the first wrong word is replaced, the small AI writes on from there, next pass

## Results

2 CPU cores, 15 GB of memory, no GPU, weights read at about 350 MB a second. Nothing of the big model is written to disk.

**Facts: 24 questions, all on the same passes**

| | Right | Big-model parameters here at once | Passes | Time for all 24 |
|---|---|---|---|---|
| 4 B alone | 9 | – | – | – |
| 4 B writes, 32 B checks strictly | **20** | 4.9 B | 10 | 14 minutes |
| 4 B writes, 32 B checks relaxed (0.3) | 19 | 4.9 B | 8 | 12 minutes |
| 4 B writes, 72 B checks relaxed (0.3) | **20** | 3.5 B | 8 | 23 minutes |

With the strict check the answer is the one that the big model would write alone. "Relaxed" lets a word pass when the big model finds it at least 0.3 times as likely as its own favourite.

One question from a cold start took 132 s and 203 s with the 32 B model and 8.3 GB of memory in total.

**Where the big model does not help**

| | 4 B alone | 4 B writes, 32 B checks (0.3) |
|---|---|---|
| 12 small Python programs, run against tests | 11 | 11 |
| 20 school maths problems with many steps | 17 | 15 |

So in these tests the 4 B model was already good enough at reasoning and simple code, and the big model added knowledge. Harder reasoning is not tested.

**The size of a batch does not matter.** 8 mixed questions with a 14 B model, strict check: 1.4, 4.6 or 9.6 billion parameters at a time gave the same eight texts in the same time (326 to 336 s). Seven of them are identical to the whole model in memory; one differs in a place name, probably from rounding. If there is memory to spare, keeping 6 of the 21 batches saved 25% of the reading and 19% of the time.

## Two looks are enough

The strict check above lets the big model look until it agrees with every word: 10 passes for 24 questions. Most of the gain comes from the first two. After that the 4 B model can finish alone:

    python3 ask.py q32 "..." 2.8 2                                      # 2.8 GB at a time, 2 looks

| 32 B, strict check | 24 new facts | 39 other facts | Read per group of questions |
|---|---|---|---|
| 4 B alone, first draft | 8 | 14 | – |
| 1 look, then the 4 B alone | 15 | 19 | 19 GB |
| **2 looks, then the 4 B alone** | **19** | **23** | **37 GB** |
| 3 looks | 19 | 23 | 55 GB |
| 4 looks | 20 | – | 73 GB |
| until it agrees with everything (10 passes) | 20 | – | 183 GB |

"24 new facts" is one group, "39 other facts" are two groups. That a large model only has to correct a few words is known from work such as [FS-GEN](https://arxiv.org/abs/2406.12295) and [BiLD](https://openreview.net/pdf?id=EfMyf9MC3t). Here it matters more than usual, because every look costs a full read of the model.

## Keeping only the neurons that mattered: failed

The obvious wish is to read the whole model once, keep only the neurons that mattered for this question, and let that small copy finish the answer. We built it: every neuron is scored over the question and the 4 B model's guess while its batch passes, the best ones are kept, and the notes of the full pass are reused.

| 32 B model | Facts right | |
|---|---|---|
| every neuron, 10 passes | 20 of 24 | |
| half of the neurons in every layer (20 B parameters, 11.6 GB) | 1 of 12 | whole sentences, wrong facts |
| 30% of the neurons (15 B parameters, 10 GB) | stopped after 2 | "Kany K K 3 1 5555666" |

On an 8 B model, with the right answer already written, the next word of a fact was the same as the full model's in 48% of the cases with 30% of the neurons, 60% with half and 71% with 70%. Sixteen settings for choosing and for filling the gaps were screened (`results/looks/j_q8a.json`, `j_q8b.json`), and none did clearly better at the same size. Choosing neurons from the prompt is known from [GRIFFIN](https://arxiv.org/abs/2404.01365), which keeps half of them and reports small losses on summaries and on questions about a given text. It does not test facts from memory.

Stopping early does not work either: after 32 of 36 layers of the 8 B model, only 39% of the words were already the final ones, and where it was 99% sure it was still wrong 18% of the time.

For calling only what is needed, see [6-only-what-is-needed](../6-only-what-is-needed).

## Designs we tried

| Design | Outcome |
|---|---|
| Batches in order, one word per pass | Works, but every word costs a full read of the model |
| Small model writes ahead, big model checks everything in one pass | **Kept.** 1,298 words of code in 12 passes |
| Many questions on the same pass | **Kept.** 24 questions cost about as much reading as the slowest one |
| Relaxed check, 0.3 | **Kept as an option.** Fewer passes, one fact lost |
| Relaxed check, 0.1 | Dropped: no faster, two facts lost |
| Second versions at uncertain words | Kept for single questions: 8 passes instead of 10 on an 8 B model |
| Each batch gives its own opinion, opinions are added up | Dropped: only 19 to 36% of the words match the full model. The batches have to pass their results on in order |
| The small model asks for help only when it is unsure | Dropped: on 63 facts it was sure about 19 of its 40 wrong answers |

## Known work

None of the parts is new. [AirLLM](https://github.com/lyogavin/airllm) runs a model layer by layer from disk. [FlexGen](https://arxiv.org/abs/2303.06865) lets many requests share each layer load. [SpecExec](https://arxiv.org/abs/2406.02532) and [SpecOffload](https://arxiv.org/abs/2505.10259) let a small model write ahead for an offloaded large one, and [StreamSpec](https://github.com/Prajwal7-2002/streamspec) describes the same for layer streaming. Relaxed checks are studied in [Judge Decoding](https://arxiv.org/abs/2501.19309) and [Fuzzy Speculative Decoding](https://arxiv.org/abs/2502.20704). We have not found a system that puts them together on a CPU and reads straight from Hugging Face without storing the model. We could not search Reddit and Hacker News, and covered Zenodo only through a web search.

## Limits

- Every pass reads the whole big model: 18.7 GB for 32 B, 41.4 GB for 72 B. On a slow line that is the waiting time.
- Both models need the same word list. The four choices here are Qwen models that share one with the 4 B model.
- Tested on x86 only. Small test sets.

## Files

`train.cpp` the engine on top of llama.cpp, `train.py` fetching and dropping, `ask.py` one question, `tests/` the test scripts as they were run (`tests/join` for the failed join and the number of looks), `results/` all answers and logs. The test with separate opinions is `tests/alone.py`, which uses `../4-normal-models/lw.py`.
