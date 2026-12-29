M=dict(
 qwen=("unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF","Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf","/tmp/live_qwen80.gguf","<|im_start|>user\n","<|im_end|>\n<|im_start|>assistant\n"),
 kimi=("bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF","moonshotai_Kimi-Linear-48B-A3B-Instruct-Q4_K_M.gguf","/tmp/live_kimi48.gguf","<|im_user|>user<|im_middle|>","<|im_end|><|im_assistant|>assistant<|im_middle|>"),
 granite=("ibm-granite/granite-4.0-h-tiny-GGUF","granite-4.0-h-tiny-Q4_0.gguf","/tmp/live_granite.gguf","<|start_of_role|>user<|end_of_role|>","<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"))
def load(n,cap=22,**k):
    from live import Live
    r,f,p,a,b=M[n]; L=Live(r,f,p,cap_gb=cap,**k); L.put("W"+a.replace("\n","\x01")+"\t"+b.replace("\n","\x01")); L.wrap=lambda q:a+q+b; return L
