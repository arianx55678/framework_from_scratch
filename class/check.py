import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from nn import gpt2_forward, embedding, load_gpt2_weights

tok = GPT2Tokenizer.from_pretrained("gpt2")
hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
ids = tok.encode("Hello, my name")
print("tokens:", ids)

with torch.no_grad():
    ref = hf(torch.tensor([ids]), output_hidden_states=True)

w = load_gpt2_weights()

# check 1: embedding
emb = embedding(ids, w)
diff = max(abs(a - b) for a, b in zip(emb.data, ref.hidden_states[0][0].flatten().tolist()))
print("embedding max diff:", diff)

# check 2: full forward
logits = gpt2_forward(ids, w, n_layer=12, n_head=12)
ref_logits = ref.logits[0].flatten().tolist()
diff = max(abs(a - b) for a, b in zip(logits.data, ref_logits))
print("logits max diff:", diff)

last = logits.data[-50257:]
print("next token:", tok.decode([last.index(max(last))]))