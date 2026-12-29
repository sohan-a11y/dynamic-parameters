# Real dynamic parameters

A small fixed core runs on an ordinary CPU. The expert parameters of a large open model stay on Hugging Face and are fetched at the moment the model's own router asks for them.

    ./build.sh
    python3 ask.py qwen "Who was the first woman to win the Abel Prize?"

| Model | Fixed core | Stays on Hugging Face |
|---|---|---|
| `qwen` Qwen3-Next 80B | 2.36 B parameters, 1.7 GB | 77.3 B in 24,576 experts |
| `kimi` Kimi-Linear 48B | 2.01 B, 1.5 GB | 47.1 B in 6,656 experts |
| `granite` Granite 4.0 h tiny | 0.90 B, 0.6 GB | 6.0 B in 2,560 experts |

## How it works
1. The model file is created at full size but empty. Only the core is downloaded into it: attention, embeddings, routers.
2. In every layer the router picks experts. `engine.cpp` stops right after that choice and prints it.
3. `live.py` reads exactly those byte ranges from Hugging Face and writes them into the file. The layer then runs.
4. Fetched experts stay on disk for later questions. The ones used least recently are removed when space runs out.

For Qwen a cut is applied: each layer uses only the experts that carry 80% of the router's weight for the question, and adds a missing one later if it carries at least 10% of a word's weight.

## Results
2 CPU cores, 15 GB of memory, no GPU. Short factual questions, "Reply with only the name, place, year or word".

| Qwen3-Next 80B | Every expert the router wants | Cut |
|---|---|---|
| 23 questions a fixed 4B model got wrong | 19 right, 23.3% of experts used | 19 right, 9.6% |
| 24 questions not used to choose the cut | 22 right, 21.9% | 22 right, 9.2% |

Kimi-Linear 48B without a cut: 20 of 22 of the same new questions right, 40.4% of experts used. With Qwen's cut only 11 of 22.

The cut was chosen on the first set. The 4B model alone gets 8 of the 24.
Live fetching without a cut gives the same text as the normal full model: 12 of 12 answers, tested on Granite.

## Limits
- The first question is slow: 5.4 GB and about 2 minutes in one recorded run, 4.4 GB and 55 seconds in another.
- Only mixture-of-experts models work. In other models every parameter is used for every word.
- The core of a very large model is large too: about 115 GB for Kimi K3.
- The cut is tested for Qwen3-Next only. The same setting makes Kimi-Linear clearly worse, so `kimi` runs without it.
- One small test set of short questions. Long texts, code and reasoning are not tested.

## Not new
Streaming experts from an SSD is well known: llama.cpp forks, SGLang, Colibri and others do it. MoE Atlas (github.com/brabema/moe-workbench) also reads model parts from Hugging Face on access.
