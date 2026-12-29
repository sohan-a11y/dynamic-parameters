# Running the site on a server

A website where a 4-billion-parameter model gets new parameters from other open LLMs while people watch. It runs on CPU. No GPU and no paid API is needed.

What happens when someone teaches it a topic:

1. Another open LLM, of any design, writes down what it knows about the topic.
2. The 4B model reads those notes once.
3. A trained generator turns what it read into 3,538,944 new parameters (a 7 MB file). A shared part of the same size is the same for every memory and is stored once.
4. The 4B model loads them and answers from them. The notes are not in the prompt.

## 1. Put it on your server

You need Ubuntu 24.04, 2 CPU cores, 8 GB of memory or more and 15 GB of free disk or more. The search in section 5 works best with its whole team on the disk: 23 GB more on a 12 GB server, 33 GB more on a 24 GB server.

**Take the largest disk you can.** On Oracle a disk gets faster as it gets larger: 480 KB per second for every GB at the standard setting. That is 24 MB per second at 50 GB and 96 MB per second at 200 GB. A 4 GB model needs almost three minutes to load from the first and 40 seconds from the second. Oracle's free allowance covers 200 GB in total.

**From a Mac or Linux computer:**

    ./push.sh path/to/private.key ubuntu@SERVER_IP public

**From Windows:**

    powershell -ExecutionPolicy Bypass -File push.ps1 -Key C:\path\private.key -Server ubuntu@SERVER_IP -Public

On Oracle Linux the user is `opc`, not `ubuntu`. The script copies this folder to the server, builds the engine (10 to 20 minutes on 2 cores), downloads about 8 GB of models, starts the site as a service and prints a public link. If the connection breaks, the server keeps working. Run the same command again to see where it is, or to send a newer version. Memories and settings are kept.

**Already logged in to the server?** Copy this folder there and run `bash go.sh`, then `./public.sh`.

Tested on Ubuntu 24.04 with an x86 processor. It is written to work on Arm (Oracle's free Ampere servers), Ubuntu 22.04 and Oracle Linux 9 too, but has not been tested there.

## 2. Open and close it

    ./public.sh                       free https link from Cloudflare; it changes when the server restarts
    ./public.sh demo.yourdomain.com   your own domain, with an automatic https certificate
    ./public.sh show                  print the current link again
    ./public.sh stop                  close it

For your own domain, point the name to the server's IP address and allow ports 80 and 443 in Oracle's security list.

## 3. The line

One request runs at a time. Up to 20 can wait. After that the page says the server is busy and the message is not sent. Someone who closes the page loses their place after two minutes. Change the number with `MAX_QUEUE` in `.env` (for example 50), then run `sudo systemctl restart dynamic-parameters`.

## 4. Open models

The page lists 125 popular open LLMs. A visitor can pick any that fits. If the server does not have it, the server fetches it from Hugging Face, uses it, and deletes the least-used ones when the disk fills up. Nobody waits for someone else's download.

- **How large?** Files up to the server's memory minus 4 GB. Models that use only a few experts for each word can be 1.5 times that, because the rest is read from disk. Both limits rise by themselves after a memory upgrade: about 8 GB on a 12 GB server and 20 GB on a 24 GB server.
- **Visitors** can fetch files up to 8 GB (`VISITOR_FETCH_GB`). You can use all that fit.
- **Any other model:** sign in at the bottom of the page with `ADMIN_TOKEN` from `.env`, and paste the model's Hugging Face link. If its page has no ready-made CPU file, the server looks for one made from the same model. The server then tests the model and says whether it works. Models that you add stay on the server. Only you can add links, because a public link box would let strangers put any file on your server.
- **On the server:** `./dp models`, `./dp add HF_LINK`.

What cannot work: models that do not write text (image, speech, search models), models that nobody has made a CPU file for, and models whose owner must approve you first. A model also has to know the topic. If it does not, its notes are wrong and the new parameters will be wrong too.

**Your Hugging Face account.** Without it, downloads share a limit with everyone at your server's address. Create a token on huggingface.co (Settings, Access Tokens) and store it on the server:

    ./dp key HF_TOKEN

It is typed hidden, kept only in `.env`, and sent only to huggingface.co.

**Models too large for this server** (Kimi K3 and others) can write notes through an API that speaks the OpenAI format. Set the address with `./dp key API_BASE` (for example `https://openrouter.ai/api/v1`) and the key with `./dp key API_KEY`. With `API_FREE_ONLY=1` only OpenRouter's free models are used. NVIDIA's free service is for prototypes only, not for a public product. Read the terms before you open the site with either one.

## 5. Automatic search

When the fixed model says that it does not know an answer, the site looks for one by itself:

1. It asks up to 6 open models (`SEARCH_MODELS`), one after another. They are the ones that knew most in our test, at most two from one family, smallest file first.
2. It stops when at least 3 have been asked and two from different families give the same answer, with more voices than any other answer. Models built from the same base count as one voice, because they repeat each other's mistakes.
3. If they do not agree, it searches the text of all model pages on Hugging Face for the names in the question and asks up to 2 (`SEARCH_FETCH`) of the models found there. Visitors get only models with at least 3 likes (`SEARCH_MIN_LIKES`).
4. When two agree, the one that knows most writes short notes, and the notes become parameters. The agreed answer is put first. Then the site asks the 4B model with its new parameters and checks the answer. If the answer was lost on the way, it learns that one fact alone.
5. If nobody agrees, nothing is learned and the page says so. The visitor can still choose to learn from one of the models.

The server fetches the 6 models in the background after the first start, as long as the disk has room. Switch that off with `SEARCH_TEAM=0`; models are then fetched when a search needs them.

If the fixed model gives a wrong answer without saying that it is unsure, the search does not start by itself. The page then shows the button "Check with other open models".

**How well does it work?** Two tests.

*Finding the rule.* 37 open models answered 39 hard questions. The fixed model got 16 right. Replaying the recorded answers through this rule:

| | Right | Wrong | No agreement | Models asked |
|---|---|---|---|---|
| 24 GB server (team includes Gemma 4 26B) | 30 | 4 | 5 | 3.8 on average |
| 12 GB server (files up to 6 GB) | 28 | 2 | 9 | 3.9 on average |

The rule was chosen on these same questions, so this table is a little too kind.

*Why not more than 6?* Asking more models did not find more facts. It found more wrong agreements. Same 39 questions, same rule:

| Models it may ask | Right | Wrong | No agreement |
|---|---|---|---|
| 6 | 30 | 4 | 5 |
| 10 | 30 | 5 | 4 |
| 17 | 30 | 6 | 3 |
| 20, no limit per family | 30 | 7 | 2 |
| all 37, no limit per family | 30 | 8 | 1 |

Asking all and weighting each vote by how reliable the model is found up to 2 more, with 3 to 5 more wrong ones. Three larger models were then tried: GLM 4.7 Flash (17 GB) knew 27 of the 39 facts, Qwen3.6 35B A3B (22 GB) 23 and gpt-oss 20b (12 GB) 6 (4 of its answers were empty, because it was still thinking at the 200-token limit). Adding the first two still gave 30 right, and 7 wrong. Seven of the 39 facts were known by none of the 40 models or by only one. To get further the search needs models far larger than this server can run. `SEARCH_MODELS` in `.env` changes the limit.

*24 new questions, live, on a 16 GB machine with the 24 GB team.* The fixed model alone got 8 right, two of them only after correcting itself in the middle of the answer. The search got 18 right, 2 wrong, 1 only partly right (the dynasty instead of the king), found no agreement for 2, and crashed on 1. After that run three faults were fixed: the crash, names that differ by one letter (Gurajada and Gurazada), and a wrong claim that the fixed model already knew the answer. The affected questions were then repeated: 19 right, 3 wrong, 1 partly right, 1 without agreement.

**When only a few models know something.** Of the 39 facts, two were known by exactly two of the 37 models. For one of them (who wrote the novel Veyi Padagalu) the search found both models and the answer. For the other (the first person killed in a crash of a powered plane) two other models agreed on the same wrong name first. Facts that no model or only one model knew were never found. That is the limit of asking for agreement: it needs two that know, and no two that share a mistake.

**Specialists.** The text search on Hugging Face finds a model by its page, not by what is inside its weights. "Ashtadhyayi" leads to 13 pages out of more than 3 million models. A model whose page does not mention the subject can't be found this way. Most small specialists have no likes, so visitors do not reach them. Set `SEARCH_MIN_LIKES=0` to change that. The files then come from people nobody has checked. They run in a process without your keys.

## 6. Backup

Public memories, the model list and the counters are copied once a day. Visitors' private memories and your keys never are.

**To your Hugging Face account**, as a private dataset. The token needs write access:

    ./dp key HF_TOKEN
    ./dp key BACKUP_HF        (type 1)
    ./dp backup

**To Google Drive**, with rclone. Run `sudo apt install rclone`, then `rclone config` once and sign in to Google when it asks. Name the storage `drive`:

    ./dp key BACKUP_RCLONE    (type drive:dynamic-parameters)
    ./dp backup

`./dp restore` brings the memories back on a new server.

## 7. Day to day

    ./dp list                                              all memories
    ./dp teach ibm-granite-granite-4-0-h-tiny "Topic"      make a public memory
    ./dp publish ID                                        show a visitor's memory to everyone
    ./dp delete ID
    ./dp key CONTACT_EMAIL                                 where the Contact us button goes
    journalctl -u dynamic-parameters -f                    logs

Read a memory's notes before you publish it. The LLM that wrote them can be wrong.

Other settings in `.env`: site name, your name and company, the company's web address (`COMPANY_URL`, empty until you have a lasting one), hourly limits per visitor (`CHATS_PER_HOUR`, `TEACH_PER_HOUR`), and how long visitor memories are kept (`KEEP_HOURS`, 24 by default).

## 8. What was measured

On 2 x86 CPU cores with 16 GB of memory, no GPU.

**Knowledge from other LLMs.** 24 factual questions were asked to the fixed 4B model and to four other LLMs. 21 cases were kept where the 4B model was wrong and the other LLM was right. The other LLM then wrote notes on the topic without seeing the question, and the notes were turned into parameters.

| Same 21 questions | Correct |
|---|---|
| Fixed 4B model | 1 |
| With dynamic parameters | 18 |
| With the notes pasted into the prompt | 19 |

**Wait before the first word**, average over 6 topics: 1.0 seconds with parameters (18 tokens to read), 5.4 seconds with the notes in the prompt (109 tokens). The fixed model alone also needs 1.0 seconds.

In the other 3 cases of the table the notes did not contain the answer. These cases were chosen because the 4B model failed them, so this shows transfer, not general quality.

**Several memories at once.** Adding memories on top of each other at full strength does not work yet. The facts get mixed up:

| Memories added together | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 8 different topics, correct of 8 | 8 | 5 | 3 | 0 | not tested |
| Similar invented companies, correct of 24 | 24 | 12 | 6 | 3 | 0 |

Lower strength did not help: two similar memories added at 0.75 gave 12 of 24, at 0.5 gave 13 of 24.

So the site asks each memory by itself, with the question cut down to that memory's subject, and then joins the answers. The cutting matters: on 8 new questions about two or three topics, passing the whole question to each memory got 5 right, and cutting it got 8 right. On 6 questions that need two memories, adding them together got 0 right and asking then joining got 6 right. With 8 memories in one answer, all 8 founders were right. The site uses up to 8 memories per answer, and each one adds several seconds on 2 cores.

**Text that carries more facts.** Two short company descriptions in one text: 22 of 24 correct. Four: 10 of 24. Eight: 5 of 24. Keep one memory to one topic.

**Where the time goes.** A search takes about 100 seconds on this machine: 34 to ask 3 or 4 models, 28 to write the notes, 14 to make the parameters, 6 to check them, and the rest for the answers. All of that is matrix arithmetic in llama.cpp (C++) and OpenBLAS. The Python web server used 0.6 seconds of processor time in a 123-second search, so rewriting it in Rust would save less than 1%. Three things do help, and are built in or up to you:

- Models stay running between questions as long as they fit in memory (`WARM_GB`, by default the memory minus 3 GB). Five searches took 462 instead of 519 seconds on 16 GB. More memory keeps more of them.
- Small files are asked first. That reads 17 GB instead of 27 GB per search. In our test the result was almost the same: 30 instead of 31 of 39 right.
- On a cloud server the disk matters most. See section 1.

**Open models.** 47 popular open LLMs with 4-bit files up to 12.3 GB, of 20 different designs, were run through the whole chain on this machine. 46 worked. The one that did not (Relic-Y2K-20B-Chat, 12.25 GB) was too slow here and hit the time limit. The files up to 8 GB suit a 12 GB server.

A 14.4 GB model (Gemma 4 26B A4B) was also fetched and used with a memory limit of 12.5 GB, reading the rest from disk: 107 seconds from the request to the new parameters. That machine's disk reads 2.8 GB a second. A slower disk makes this slower.

"Worked" means that the model wrote notes and the notes became parameters. It does not mean that the notes were right. The test topic was the discovery of hafnium, which the fixed 4B model gets wrong. In 45 cases the 4B model was then asked for the city: 15 answers were right (Copenhagen). In the other cases the notes did not name the place, named a wrong one or contradicted themselves. Larger models knew more.

## 9. Known limits

- On 2 cores a compared answer takes about half a minute, teaching takes one to four minutes and a search about two. The first search after a restart takes longer, because the models come from disk.
- Exact numbers are the weakest point. Some change slightly on the way into the parameters.
- The LLM that writes the notes can be wrong. Granite once wrote that hafnium was discovered in 1903 by Niels Bohr. It was 1923, by Coster and de Hevesy.
- In a search the models may answer "unknown", and small ones sometimes do so for things they do know. None of the six named the painter of the Paris Opera ceiling (Marc Chagall), though Phi 3 mini knows it when asked without that way out.
- "Choose for me" picks memories by matching words, not with a trained selector. It can miss a question that uses different words.
- Chat mode sends the last three messages as ordinary text. Only the topic knowledge is in the parameters.
- Pasting the notes into the prompt is still a little more accurate for short text. The point of this demo is that the knowledge is in the parameters.
- The receiving model can't be swapped freely. The generator was trained for `Qwen3-4B-Instruct-2507`. Its authors also published generators for `gemma-2-2b-it` and `Mistral-7B-Instruct-v0.2`. Any other receiving model needs a new generator, trained on GPUs.

## 10. Licences

| Part | Licence |
|---|---|
| Qwen3-4B-Instruct-2507, Granite 4.0 | Apache 2.0 |
| Other models | Shown next to each model on the page. Check it before commercial use |
| llama.cpp | MIT |
| Doc-to-LoRA code by Sakana AI | MIT |
| Doc-to-LoRA trained generator file | Its Hugging Face page states no licence. Ask Sakana AI before you sell anything built on it. A generator with a clear licence exists for another receiving model: Anamnesis for Qwen3-8B (Apache 2.0), not tested here |
| Anek Latin typeface | SIL Open Font Licence |
