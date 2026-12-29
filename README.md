# Dynamic Parameters

A 4-billion-parameter language model that gets new parameters from other open LLMs while it answers. When it doesn't know something, it asks up to six other models. If two unrelated ones agree, a hypernetwork turns their answer into 3.5 million new parameters, and the model answers with those. The answer is not in the prompt. It all runs on 2 CPU cores.

![A real search, played 8 times faster](docs/demo.gif)

## How it works

1. The fixed model (Qwen3-4B-Instruct-2507, 4-bit) says that it doesn't know.
2. Open models are asked one after another, smallest file first. Models built from the same base count as one voice.
3. When two agree, the one that knows most writes four or five sentences about the topic.
4. The 4B model reads those once. Sakana AI's trained [Doc-to-LoRA](https://arxiv.org/abs/2602.15902) generator turns its hidden states into 3,538,944 parameters, a 7 MB file.
5. llama.cpp loads the file. The site asks the question again without the notes and checks that the answer came through.

If nobody agrees, nothing is learned and the page says so. Visitors can also pick one of 125 catalogued open models themselves or teach it their own text. The owner can add any other model by its Hugging Face link.

## Results

All on 2 x86 cores and 16 GB of memory, no GPU.

| | Fixed 4B model | With new parameters | Notes in the prompt |
|---|---|---|---|
| Facts it got wrong and another LLM knew | 1 of 21 | 18 of 21 | 19 of 21 |
| Questions about an invented company | 0 of 10 | 8 of 10 | 10 of 10 |
| Wait before the first word | 1.0 s | 1.0 s | 5.4 s |

**The automatic search, on 24 questions it was not tuned on:** the fixed model got 8 right and the search 18. Two were wrong, one was partly right, two had no agreement and one crashed (since fixed).

**Asking more models did not help.** We recorded the answers of 37 open models to 39 hard questions and replayed them:

| Models it may ask | Right | Wrong | No two agree |
|---|---|---|---|
| 6 | 30 | 4 | 5 |
| 10 | 30 | 5 | 4 |
| 17 | 30 | 6 | 3 |
| 20, no limit per family | 30 | 7 | 2 |
| all 37, no limit per family | 30 | 8 | 1 |

The six-model team and the rule were chosen on these same questions, so the first line is a little too kind. The trend is the point: unrelated models share mistakes, and more voices means more chances for two to repeat the same one.

Check it yourself with nothing but Python:

    python bench/score.py
    python bench/score.py --models

The questions, all 40 models' answers and the live run are in [bench/](bench/).

## What does not work

- **It is slow.** A search takes about 100 seconds here, and several minutes on a cloud disk that reads 50 MB a second.
- **Two models can agree on a wrong answer.** Both wrong answers in the live test came from that.
- **Numbers drift.** Dates and figures sometimes change on the way into the parameters.
- **Memories can't be added together.** With 8 different topics added up, every fact was lost. So the site asks each memory separately and joins the answers.
- **Pasting the notes into the prompt is still a little more accurate** for short text. The parameters save the reading time on every later question.
- **The receiving model can't be swapped freely.** Each one needs its own trained generator.

## Run it

Ubuntu 24.04, 2 cores, 8 GB of memory and 15 GB of disk or more. The installer compiles llama.cpp and downloads about 8 GB of models.

    git clone https://github.com/sohan-a11y/dynamic-parameters
    cd dynamic-parameters
    ./install.sh
    ./dp run          # http://127.0.0.1:8000, only needed where systemd is missing

[docs/server.md](docs/server.md) has everything else: a public address, the waiting line, adding models, backup, settings and the longer test notes. Tested on x86 Ubuntu 24.04. It should also run on Arm and Oracle Linux, but nobody has tried yet. Reports are welcome.

## What is ours and what is not

Generating parameters at run time is not our idea. This project stands on:

- [Doc-to-LoRA](https://github.com/SakanaAI/doc-to-lora) by Sakana AI: the method and the trained generator. `engine/weightgen.py` is our own CPU version of its forward pass, in NumPy.
- [Infinite-Parameter LLMs](https://arxiv.org/abs/2609.18842), the paper that made us start.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), which runs every model here.

Close relatives are [SHINE](https://arxiv.org/abs/2602.06358), [DPPM](https://arxiv.org/abs/2610.11776) and [RPMem](https://arxiv.org/abs/2609.23466), and the company [Nace.AI](https://nace.ai) uses a hypernetwork to make models for businesses. A study of [how Doc-to-LoRA handles wrong facts and distractors](https://arxiv.org/abs/2611.30825) is worth reading next to our results.

What we add is the part around it: open models of many designs as the source of knowledge, the search with a vote between unrelated families, the check that the new parameters give the answer back, and the whole chain on an ordinary CPU. If you know earlier work that does this, please open an issue and we will list it.

## Who

[Sohan Merugu](https://github.com/sohan-a11y), Artifex, Hyderabad. Most of the code was written with Claude. We are looking for GPUs to train a generator for a larger model, and for teams whose knowledge changes often and has to stay on their own machines. Open an issue to get in touch.

## Licence

The code here is Apache 2.0. The installer downloads the generator from Sakana AI's Hugging Face page, which states no licence for that file, so ask them before commercial use. Every model keeps its own licence.
