# Research log: can a small model borrow the real parameters of a big one?

The demo in this repository turns *answers* from other models into new parameters. This folder is about the harder question: fetching the big model's **own** parameters, only when they are needed, on 2 CPU cores with no GPU.

Everything here was measured on one x86 machine with 2 cores and 15 GB of memory. The test sets are small, so read the numbers as directions, not as benchmarks. Scripts are kept as they were run, so some contain paths of that machine.

| Folder | Question | Short answer |
|---|---|---|
| [1-copy-raw-parameters](1-copy-raw-parameters) | Can blocks be copied from one model into a different one? | No. A block from another model helped no more than random numbers. Adapters made for the same base model do load at run time. |
| [2-pictures-sound-video](2-pictures-sound-video) | Can what was seen or heard become parameters of a text-only model? | Yes: pictures 37 of 40, video 21 of 25, speech 12 of 24. With nothing loaded: 4, 5 and 0. Load one kind at a time, because all three at full strength get mixed up. |
| [3-expert-models](3-expert-models) | Can the experts of a mixture-of-experts model be fetched while it answers? | Yes. Qwen3-Next 80B keeps 2.4 B parameters here, uses about 9% of its experts for a short question and got 22 of 24 new questions right. |
| [4-normal-models](4-normal-models) | Does it work for normal (dense) models, neuron by neuron? | Partly, and better the larger the model is. Tested up to 253 B parameters. |
| [5-batches](5-batches) | Can a whole normal model be used with only a few billion of its parameters here at a time? | Yes. A 4 B model writes, a 32 B or 72 B model checks in batches and is dropped again. Facts go from 9 to 20 right of 24, with at most 3.5 to 4.9 B parameters of the big model in memory. Two looks at the big model already give 19. Keeping only the neurons that mattered does not work. |
| [6-only-what-is-needed](6-only-what-is-needed) | Can a very big model be used while only the needed parts are called? | **Yes, if it is built in separate parts.** Qwen3.8-Flash-Next has 177 B parameters. 5 B stay here, 9% of the experts and a few table rows are fetched live: 23 of 24 new facts right in about 25 s each, 6 of 6 Python programs. |
| [7-normal-models-next](7-normal-models-next) | Can a normal model be converted into callable parts while it streams in? | A reading note with the closest work. The test is in folder 8. |
| [8-one-neuron-per-name](8-one-neuron-per-name) | Can facts of a normal 70 B or 253 B model be called one by one, without storing that model? | **Yes, for facts about names.** The giant is read once as a stream and what it says about a name is pressed into one new neuron, 3 KB. A 3 B model with these neurons reaches the level of the giant: 149 of 300 random facts against 73 alone and 146 for the 70 B model. The giant's own neurons can't be called one by one. New questions work without anybody knowing the answers: 100 of them took 43 minutes on this computer, 18 right alone, 38 with the new neurons, 39 for the 70 B model. |
| [9-skills-and-facts-without-names](9-skills-and-facts-without-names) | Can skills, and facts without a name, be called too? | **Yes, for narrow skills that a program can check.** The meaning of a question calls the right part. Solutions that a normal 70 B model corrected while it streamed past, and practice in everyday words, are pressed into one 4 MB part per skill. 150 new everyday questions: 63 right alone, 124 with the called parts (maths 16 to 39 of 40, code 29 to 44 of 60). Quiz questions without a name: 190 alone, 238 with called neurons, 241 for the giant. Everything mixed, 719 questions: 308 to 449. |
| [10-which-weights-are-wrong](10-which-weights-are-wrong) | Can a program see which weights are wrong, and write the right numbers? | **It can, for one skill at a time.** Every lesson votes on every weight; two halves of the lessons agree on 92% of the strongest votes. But skills want opposite numbers for the same weight. All 15 corrections written into one model: 23 of 240 right. The same ones called one at a time: 212. Alone: 99. Numbers by formula, without training steps: 31 of 50 new questions (alone 20, trained bank 45). |

## Coding, commands and chat with fetched experts

Qwen3-Next 80B, experts fetched live, with the cut that is described in [3-expert-models](3-expert-models):

| | Passed | Experts used | Time |
|---|---|---|---|
| Python functions, run against tests | 10 of 12 | 21% | 2 minutes each, about 1 word a second |
| Linux commands, run in a test folder | 5 of 5 | 9% | 19 s each |
| Chat answers that can be checked | 4 of 4 | 13% | 57 s each |

The two failed programs also failed with every expert the model asked for. In one Hindi answer the cut caused a wrong word (yeast instead of milk solids). Without the cut the word was right.

## Videos

[Two papers explained](../docs/videos/two-papers-explained.mp4), [part 2](../docs/videos/two-papers-explained-part-2.mp4), [how the demo works](../docs/videos/how-dynamic-parameters-works.mp4), [real parameters from an 80 B model, a real recording](../docs/videos/real-dynamic-parameters.mp4), [one batch at a time](../docs/videos/one-batch-at-a-time.mp4), [only what is needed](../docs/videos/only-what-is-needed.mp4), [one neuron per name](../docs/videos/one-neuron-per-name.mp4), [skills and facts without names](../docs/videos/skills-and-facts-without-names.mp4), [which weights are wrong](../docs/videos/which-weights-are-wrong.mp4).
