import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# Linear Model
class LinearLM(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        emb = self.embed(idx)         # (B, T, E)
        logits = self.fc(emb)         # (B, T, V)
        return logits

# Tiny Shakespeare
# def load_shakespeare(file_path):
#     text = open(file_path, "r").read()
#     chars = sorted(list(set(text)))
#     stoi = {c:i for i,c in enumerate(chars)}
#     itos = {i:c for c,i in stoi.items()}

#     encode = lambda s: torch.tensor([stoi[c] for c in s], dtype=torch.long)
#     decode = lambda t: ''.join([itos[int(i)] for i in t])

#     data = encode(text)
#     return data, stoi, itos
def load_shakespeare(file_path):
    text = open(file_path, "r").read()
    chars = sorted(list(set(text)))
    stoi = {c:i for i,c in enumerate(chars)}
    itos = {i:c for c,i in stoi.items()}

    encode = lambda s: torch.tensor([stoi[c] for c in s], dtype=torch.long)
    decode = lambda t: ''.join([itos[int(i)] for i in t])

    data = encode(text)
    n = int(0.9 * len(data))
    return data[:n], data[n:], stoi, itos, decode


class CharDataset(Dataset):
    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        chunk = self.data[idx:idx+self.block_size+1]
        return chunk[:-1], chunk[1:]
    
# ---------------- Plotting ---------------------
def plot_loss(train_losses, out_file):
    plt.figure(figsize=(6,4))
    plt.plot(train_losses)
    plt.xlabel("Epochs")
    plt.ylabel("Training Loss")
    plt.title("Training Loss Curve")
    plt.savefig(out_file)
    plt.close()


def plot_two_axes(x, y, xlabel, ylabel, out_file, title):
    plt.figure(figsize=(6,4))
    plt.plot(x, y, marker='o')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.savefig(out_file)
    plt.close()
    
def estimate_flops(model, seq_len):
    flops = 0
    for p in model.parameters():
        flops += p.numel()
    return flops * seq_len
    
    
# ---------------- Training ----------------
def train_one_epoch(model, train_loader, lr, epochs=5):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses = []
    for epoch in range(epochs):
        for xb, yb in train_loader:
            logits = model(xb)
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B*T, V), yb.view(B*T))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()      
        train_losses.append(loss.item())
        if (epoch+1) % 50 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")   
    return train_losses

# ---------------- Evaluate ----------------
def eval_ll(model, test_loader):
    losses = []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb)
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B*T, V), yb.view(B*T))
            losses.append(loss.item())
    return sum(losses) / len(losses)

def generate_text(model, stoi, itos, decode, block_size, prompt="HAMLET:", length=100):
    text = prompt
    model.eval()
    idx = torch.tensor([stoi[c] for c in prompt], dtype=torch.long)[None, :]
    for _ in range(length):
        if idx.size(1) > block_size:
            idx_cond = idx[:, -block_size:]
        else:
            idx_cond = idx
        logits = model(idx_cond)
        probs = F.softmax(logits[:, -1, :], dim=-1)
        next_idx = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_idx), dim=1)
        itos_int = int(next_idx)
        text += itos[itos_int]
    return text
   

# def generate_text(model, stoi, itos, decode, block_size, prompt="HAMLET:", length=100):
#     text = prompt
#     model.eval()
#     idx = torch.tensor([stoi[c] for c in prompt], dtype=torch.long)[None, :]
#     for _ in range(length):
#         if idx.size(1) > block_size:
#             idx_cond = idx[:, -block_size:]
#         else:
#             idx_cond = idx
#         logits = model(idx_cond)
#         probs = F.softmax(logits[:, -1, :], dim=-1)
#         next_idx = torch.multinomial(probs, num_samples=1)
#         idx = torch.cat((idx, next_idx), dim=1)
#         itos_int = int(next_idx)
#         text += itos[itos_int]
        
        
        # text += decode(next_idx.squeeze())
        # text += itos[int(next_idx)]
        

    return text

def main(out_file_path="../report_src/tinyshakespeare_experiments/"):
    # embed_dim = [32, 64, 128]
    # context_size = [16, 32, 64]
    # lrs = [1e-2, 1e-3, 1e-4]
    embed_dim = [32]
    context_size = [16]
    lrs = [3e-3]
    max_epochs = 500
    train_data, test_data, stoi, itos, decode = load_shakespeare("../datasets/tiny_shakespeare/tiny_shakespeare.txt")
    # test_data, _, _ = load_shakespeare("../datasets/tiny_shakespeare/test.txt") 
    
    results = []
    
    for context in context_size:
        for embed in embed_dim:
            for lr in lrs:
                print(f"Training with context_size={context}, embed_dim={embed}, lr={lr}")
                ds_train = CharDataset(train_data, context)
                ds_test = CharDataset(test_data, context)
                train_loader = DataLoader(ds_train, batch_size=32, shuffle=True)
                test_loader = DataLoader(ds_test, batch_size=32)
                model = LinearLM(vocab_size=len(stoi), embed_dim=embed)
                train_losses = train_one_epoch(model, train_loader, lr, epochs=max_epochs)
                test_ll = eval_ll(model, test_loader)
                flops = estimate_flops(model, context)
                results.append({"embed_dim": embed, "context_size": context, "lr": lr, "log_likelihood": test_ll, "flops": flops})
                plot_loss(train_losses, f"{out_file_path}loss_embed{embed}_ctx{context}_lr{lr}.png")
    # ------------------ Final Plots ------------------
    # Linear: LL vs context               
    contexts = [r["context_size"] for r in results]
    lls = [r["log_likelihood"] for r in results]
    plot_two_axes(contexts, lls, "Context", "Log-Likelihood", f"{out_file_path}ll_vs_context.png", 
                  "Linear Model: Log-Likelihood vs Context Size")
    
    # FLOPS vs LL
    flops = []
    lls = []
    for r in results:
        flops.append(r["flops"])
        lls.append(r["log_likelihood"])
    plot_two_axes(flops, lls, "FLOPS", "Log-Likelihood", f"{out_file_path}ll_vs_flops.png", 
                  "Linear Model: Log-Likelihood vs FLOPS")
    
    # ------------------ Best Hyperparameters ------------------
    best_config = min(results, key=lambda x: x["log_likelihood"])
    print("Best Hyperparameters:")
    print(best_config)
    # Generate text with best model
    best_model = LinearLM(vocab_size=len(stoi), embed_dim=best_config["embed_dim"])
    generated_text = generate_text(best_model, stoi, itos, decode=decode, block_size=best_config["context_size"], prompt="HAMLET:", length=100)
    with open(f"{out_file_path}generated_text.txt", "w") as f:
        f.write(generated_text)
    print("Generated Text:")
    print(generated_text)
    
    
    
if __name__ == "__main__":
    main()
    
    
    
    