<h1 align="center">
  <img src="docs/media/header.png" width="100%" alt="Dynamic Parameters: a 4B model that asks other open LLMs what it doesn't know, and turns the answer into new parameters. On 2 CPU cores.">
</h1>

<p align="center">
  <a href="https://github.com/sohan-a11y/dynamic-parameters/releases"><img src="https://img.shields.io/github/v/release/sohan-a11y/dynamic-parameters?color=3D469E" alt="Latest release"></a>
  <a href="https://doi.org/10.5281/zenodo.25749139"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25749139-3D469E" alt="DOI 10.5281/zenodo.25749139"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache%202.0-3D469E" alt="Apache 2.0 licence"></a>
  <a href="https://huggingface.co/datasets/Sohan68826/open-llm-rare-facts"><img src="https://img.shields.io/badge/Hugging%20Face-test%20data-F5A300" alt="Test data on Hugging Face"></a>
  <img src="https://img.shields.io/badge/runs%20on-2%20CPU%20cores%2C%20no%20GPU-F5A300" alt="Runs on 2 CPU cores, no GPU">
</p>

<p align="center">
  <a href="#asking-more-models-made-it-worse">The surprise</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#what-does-not-work">What does not work</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#fool-the-models">Fool the models</a>
</p>

**A 4-billion-parameter model hits a question it can't answer. It asks up to six other open LLMs, one after another. If two unrelated ones agree, a hypernetwork turns their answer into 3.5 million new parameters, and the model answers with those.** The answer is not in the prompt. It all runs on 2 CPU cores.

<p align="center">
  <img src="docs/demo.gif" alt="A real search, played 8 times faster">
  <br><em>A real search, played 8 times faster</em>
</p>

## Asking more models made it worse

We recorded the answers of 37 open models to 39 hard questions and replayed them through one rule: stop when two models from different families agree.

![Asking 6 models gives 30 right and 4 wrong. Asking all 37 gives 30 right and 8 wrong.](docs/media/more-models-more-wrong.png)

It happened in a second set of questions too. Asked for the first woman to win the Abel Prize, two unrelated models said Maryam Mirzakhani. She won the Fields Medal. The answer is Karen Uhlenbeck.

The six-model team and the rule were chosen on the 39 questions, so the six-model line is a little too kind. The trend is the point: unrelated models share mistakes, and more voices means more chances for two to repeat the same one.

<details>
<summary>The numbers as a table</summary>

| Models it may ask | Right | Wrong | No two agree |
|---|---|---|---|
| 6 | 30 | 4 | 5 |
| 10 | 30 | 5 | 4 |
| 17 | 30 | 6 | 3 |
| 20, no limit per family | 30 | 7 | 2 |
| all 37, no limit per family | 30 | 8 | 1 |

</details>

Check it yourself with nothing but Python:

    python bench/score.py
    python bench/score.py --models

The questions, all 40 models' answers and the live run are in [bench/](bench/).

## How it works

![1. It doesn't know. 2. It asks around. 3. Two agree. 4. It learns.](docs/media/how-it-works.png)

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

## New: borrowing the real parameters

The demo above turns *answers* into parameters. The [research folder](research/) goes further, still on 2 CPU cores. It fetches the big models' own parameters while they answer, and where that isn't possible, it converts what a giant knows into small parts that can be called:

- **One neuron per name:** [normal models with 70 B and 253 B parameters](research/8-one-neuron-per-name), read as a stream and never stored. What they say about a name becomes one new neuron of 3 KB, and the name in a question calls it over the internet. With these neurons a 3 B model gets 149 of 300 random facts right, against 73 alone and 146 for the 70 B model itself. Facts about names only.
- **Skills, and facts without a name:** [the meaning of a question calls a small part](research/9-skills-and-facts-without-names). A normal 70 B model corrects practice solutions while it streams past, and they become one 4 MB part per skill. 150 new everyday questions in maths, code and logic: 63 right alone, 124 with the called parts. 15 narrow skills so far. [Video](docs/videos/one-neuron-per-name.mp4).
- **Which weights are wrong:** [a program can see it, for one skill at a time](research/10-which-weights-are-wrong). The same weight is too low for one skill and too high for another. Written into one model together, 15 corrections ruin it (23 of 240 right, alone 99). Called one at a time they work (212). [Film, 2 minutes](docs/videos/which-weights-are-wrong.mp4).
- **Only what is needed:** [177 B Qwen3.8-Flash-Next](research/6-only-what-is-needed) with 5 B parameters here. About 9% of its experts and 16 small table rows per word are fetched for a short question. 23 of 24 facts right, 6 of 6 programs. [Video](docs/videos/only-what-is-needed.mp4).
- **Expert models:** [80 B Qwen3-Next](research/3-expert-models) with 2.4 B parameters here. About 9% of its experts are fetched for a short question. 22 of 24 facts right.
- **Normal models:** [32 B and 72 B models in batches](research/5-batches). The 4 B model writes, the big one checks, and at most 3.5 to 4.9 B of its parameters are here at once. 20 of 24 facts right, against 9 for the 4 B model alone.
- **How few neurons are enough:** [measured up to 253 B parameters](research/4-normal-models).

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

## Fool the models

Do you know a question that would trip up most LLMs? [Send it in](https://github.com/sohan-a11y/dynamic-parameters/issues/new?template=fool-the-models.yml) with the right answer. We run it and post what each model said. The questions where the vote fails in a new way are the ones we learn from most.

## What is ours and what is not

Generating parameters at run time is not our idea. This project stands on:

- [Doc-to-LoRA](https://github.com/SakanaAI/doc-to-lora) by Sakana AI: the method and the trained generator. `engine/weightgen.py` is our own CPU version of its forward pass, in NumPy.
- [Infinite-Parameter LLMs](https://arxiv.org/abs/2609.18842), the paper that made us start.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), which runs every model here.

Close relatives are [SHINE](https://arxiv.org/abs/2602.06358), [DPPM](https://arxiv.org/abs/2610.11776) and [RPMem](https://arxiv.org/abs/2609.23466), and the company [Nace.AI](https://nace.ai) uses a hypernetwork to make models for businesses. A study of [how Doc-to-LoRA handles wrong facts and distractors](https://arxiv.org/abs/2611.30825) is worth reading next to our results.

What we add is the part around it: open models of many designs as the source of knowledge, the search with a vote between unrelated families, the check that the new parameters give the answer back, and the whole chain on an ordinary CPU. If you know earlier work that does this, please open an issue and we will list it.

## Who

[Sohan Merugu](https://github.com/sohan-a11y), Hyderabad. Most of the code was written with Claude. We are looking for GPUs to train a generator for a larger model, and for teams whose knowledge changes often and has to stay on their own machines. Open an issue to get in touch.

## Cite it

Use "Cite this repository" at the top right of this page, or the DOI [10.5281/zenodo.25749139](https://doi.org/10.5281/zenodo.25749139), which always leads to the newest version.

## Licence

The code here is Apache 2.0. The installer downloads the generator from Sakana AI's Hugging Face page, which states no licence for that file, so ask them before commercial use. Every model keeps its own licence.
