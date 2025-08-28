# test_stream_cpu.py  —— 官方 TextStreamer，边算边打
import torch, sys
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from peft import PeftModel

model_id = r"D:\li-expert\pytorch-ds-r1-1.5b"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

# 结束符
tokenizer.eos_token = "<|end|>"
tokenizer.pad_token = "<|end|>"

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="cpu",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(model, "adapter")
model.eval()

def chat(prompt: str):
    full = f"<|user|>{prompt}<|end|><|assistant|>"
    inputs = tokenizer(full, return_tensors="pt")

    # 官方流式打印器
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    # 边算边打
    model.generate(
        **inputs,
        max_new_tokens=4000,
        do_sample=False,

        temperature=0.8,
        
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        streamer=streamer,
    )

if __name__ == "__main__":
    print("🤖 流式 CPU 模型已就绪：")
    while True:
        q = input("\n>>> ").strip()
        if not q:
            break
        chat(q)