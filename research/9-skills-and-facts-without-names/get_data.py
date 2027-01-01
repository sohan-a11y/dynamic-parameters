"""Fetches the three public sets of questions that the scripts use: TriviaQA (quiz), SciQ (science), GSM8K (word problems)"""
import os, urllib.request
H = "https://huggingface.co/datasets"; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
for name, at in dict(trivia_val="mandarjoshi/trivia_qa/resolve/main/rc.nocontext/validation", sciq_train="allenai/sciq/resolve/main/data/train", gsm_train="openai/gsm8k/resolve/main/main/train", gsm_test="openai/gsm8k/resolve/main/main/test").items():
    f = f"{D}/{name}.parquet"
    if not os.path.exists(f): urllib.request.urlretrieve(f"{H}/{at}-00000-of-00001.parquet", f); print(name, os.path.getsize(f))
