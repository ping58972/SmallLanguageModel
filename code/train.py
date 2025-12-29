import torch, torch.nn.functional as F
from utils import create_scheduler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def build_optimizer(model, opt_name, lr):
    if opt_name.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    elif opt_name.lower() == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")


def train_one(model, train_loader, lr, opt_name, scheduler_type, epochs):
    model = model.to(DEVICE)
    opt = build_optimizer(model, opt_name, lr)
    sched = create_scheduler(opt, scheduler_type, epochs)

    losses = []
    lrs = []

    for ep in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            B,T,V = logits.shape
            loss = F.cross_entropy(logits.view(B*T,V), yb.view(B*T))

            opt.zero_grad()
            loss.backward()
            opt.step()

        sched.step()
        losses.append(loss.item())
        lrs.append(opt.param_groups[0]["lr"])
        print(f"[epoch {ep}] loss={loss.item():.4f}, lr={lrs[-1]:.6f}, opt={opt_name}")

    return losses, lrs, model


def eval_ll(model, test_loader):
    model.eval()
    losses = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            B,T,V = logits.shape
            loss = F.cross_entropy(logits.view(B*T,V), yb.view(B*T))
            losses.append(loss.item())
    return sum(losses)/len(losses)

def generate_text(model, stoi, itos, block, prompt="HAMLET:", steps=100):
    model.eval()
    # Handle unknown characters in prompt safely
    unk_id = None
    if "<unk>" in stoi:
        unk_id = stoi["<unk>"]
    # Encode prompt with safe fallback
    def safe_encode_char(c):
        if c in stoi:
            return stoi[c]
        if c.lower() in stoi:
            return stoi[c.lower()]
        if unk_id is not None:
            return unk_id
        # If no unknown token exists: fallback to first vocab entry
        return 0  

    encoded = [safe_encode_char(c) for c in prompt]
    idx = torch.tensor([encoded], dtype=torch.long, device=DEVICE)

    # Autoregressive generation
    for _ in range(steps):
        # Use only last `block` characters as context
        idx_cond = idx[:, -block:]

        logits = model(idx_cond)
        probs = F.softmax(logits[:, -1, :], dim=-1)

        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)

    # Decode output
    out = "".join([itos[int(i)] for i in idx[0]])
    return out


# def generate_text(model, stoi, itos, block, prompt="HAMLET:", steps=100):
#     model.eval()
#     idx = torch.tensor([[stoi[c] for c in prompt]], device=DEVICE)
#     for _ in range(steps):
#         logits = model(idx[:, -block:])
#         prob = F.softmax(logits[:, -1], dim=-1)
#         next_id = torch.multinomial(prob, 1)
#         idx = torch.cat([idx, next_id], dim=1)
#     return "".join([itos[int(i)] for i in idx[0]])