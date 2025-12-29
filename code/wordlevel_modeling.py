import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import load_data, CharDataset
from utils import *
from models import *
from train import train_one, eval_ll, generate_text
import json, os, time
import matplotlib.pyplot as plt

"""
- trains the best architectures
- runs the best hyperparameter
- logs results to CSV
- evaluates LL
- generates HAMLET continuation
- makes plots
"""


def run_experiment(out_file_path, dataset_path, hps_path, prompt):
    train_data, valid_data, test_data, stoi, itos, vocab = load_data(path=dataset_path)

    with open(hps_path) as f:
        hps = json.load(f)

    csv_header = ["model","params","context","lr","opt","scheduler","train_losses","test_ll","flops" ,"time_consume","generate_text"]
    csv_file = f"{out_file_path}results.csv"
    with open(csv_file, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow(csv_header)
    
    best = {"ll": 1e9}
    
    plot_data = {
    "linear": {"contexts": [],"embed":[], "batch":[], "lls": [], "flops": []},
    "mlp": {"hiddens": [],"layers": [],"embed":[],  "lls": [], "flops": []},
    "attn": {"heads": [],"contexts": [],"embed":[],  "lls": [], "flops": []},
    "transformer": {"layers": [], "heads": [],"embed":[],  "lls": [], "flops": []},
    "all_flops": []
    }

    for family, cfg in hps.items():
        plt.figure(figsize=(15, 12))
        for hp in cfg["sweep"]:
            each_sweep_start = time.time()
            context = hp["context"]
            train_ds = CharDataset(train_data, context)
            test_ds  = CharDataset(test_data,  context)
            train_loader = DataLoader(train_ds, batch_size=hp["batch"], shuffle=True)
            test_loader  = DataLoader(test_ds,  batch_size=hp["batch"])

            # Build model
            if family == "linear":
                model = LinearLM(vocab, hp["embed"])
            elif family == "mlp":
                model = MLPLM(vocab, hp["embed"], hp["hidden"], hp["layers"])
            elif family == "attn":
                model = SelfAttentionLM(vocab, hp["embed"], hp["heads"])
            elif family == "transformer":
                model = TransformerLM(vocab, hp["embed"], hp["layers"], hp["heads"])
            else:
                raise ValueError("Unknown model")

            # Train
            losses, lrs, model = train_one(
                model, train_loader,
                hp["lr"], hp["opt"], hp["sched"], hp["epochs"]
            )
            plt.plot(losses, label=f"{hp}")
            # Eval
            ll = eval_ll(model, test_loader)
            flops = estimate_flops(model, context)
            
            if family == "linear":
                plot_data["linear"]["contexts"].append(context)
                plot_data["linear"]["embed"].append(hp["embed"])
                plot_data["linear"]["batch"].append(hp["batch"])
                plot_data["linear"]["lls"].append(ll)
                plot_data["linear"]["flops"].append(flops)
                plot_data["all_flops"].append((flops, ll))
            elif family == "mlp":
                plot_data["mlp"]["hiddens"].append(hp["hidden"])
                plot_data["mlp"]["layers"].append(hp["layers"])
                plot_data["mlp"]["embed"].append(hp["embed"])
                plot_data["mlp"]["lls"].append(ll)
                plot_data["mlp"]["flops"].append(flops)
                plot_data["all_flops"].append((flops, ll))
            elif family == "attn":
                plot_data["attn"]["heads"].append(hp["heads"])
                plot_data["attn"]["contexts"].append(context)
                plot_data["attn"]["embed"].append(hp["embed"])
                plot_data["attn"]["lls"].append(ll)
                plot_data["attn"]["flops"].append(flops)
                plot_data["all_flops"].append((flops, ll))
            elif family == "transformer":
                plot_data["transformer"]["layers"].append(hp["layers"])
                plot_data["transformer"]["heads"].append(hp["heads"])
                plot_data["transformer"]["embed"].append(hp["embed"])
                plot_data["transformer"]["lls"].append(ll)
                plot_data["transformer"]["flops"].append(flops)
                plot_data["all_flops"].append((flops, ll))
            else:
                raise ValueError("Unknown model")
            end_each_sweep =  time.time() - each_sweep_start
            print(f"Finished {family} with HPs {hp} => Test LL: {ll:.4f}, FLOPs: {flops/1e6:.2f}M, Time: {end_each_sweep:.2f}s")
            txt = generate_text(model, stoi, itos, context, prompt=prompt, steps=100)
            # Record CSV
            record_csv(csv_file, [
                family, hp, context, hp["lr"], hp["opt"], hp["sched"], losses, ll, flops, end_each_sweep, txt
            ])

            # Track best
            if ll < best["ll"]:
                best = {
                    "family": family,
                    "hp": hp,
                    "ll": ll,
                    "model": model,
                    "context": context
                }
            
            # Plot loss
            # plot_curve(losses, f"{family}_loss_context{context}", out_file_path)
        print("\nGenerating each family plots...\n")
        plt.title(f"{family} Training Losses")
        plt.xlabel("Epoch")
        plt.ylabel("Training Loss")
        plt.legend()
        plt.savefig(f"{out_file_path}{family}_training_losses.png")
        plt.close()
    # Linear: LL vs context 
    if len(plot_data["linear"]["contexts"]) > 0:
        plt.figure()
        plt.plot(plot_data["linear"]["contexts"], plot_data["linear"]["lls"], label="Context Length")
        plt.plot(plot_data["linear"]["embed"], plot_data["linear"]["lls"], label="Embed")
        plt.plot(plot_data["linear"]["batch"], plot_data["linear"]["lls"], label="Batch Size")
        plt.legend()
        plt.xlabel("params: embed, batch, context")
        plt.ylabel("Test Log-Likelihood")
        plt.title("Linear Model: LL vs embed, batch, context")
        plt.savefig(f"{out_file_path}linear_ll_vs_3hps.png")
        plt.close()
    # Linear: LL vs FLOPs   
    if len(plot_data["linear"]["flops"]) > 0:
        plt.figure()
        plt.plot(plot_data["linear"]["flops"], plot_data["linear"]["lls"])
        plt.xlabel("Training FLOPs (approx)")
        plt.ylabel("Test Log-Likelihood")
        plt.title("Linear Model: Test LL vs Training FLOPs")
        plt.savefig(f"{out_file_path}linear_ll_vs_flops.png")
        plt.close()


    # MLP: LL vs hidden dimension 
    if len(plot_data["mlp"]["hiddens"]) > 0:
        scale_factor = 16
        layers = [l*scale_factor for l in plot_data["mlp"]["layers"]]
        plt.figure()
        plt.plot(plot_data["mlp"]["hiddens"], plot_data["mlp"]["lls"], label="Hidden Dimension")
        plt.plot(plot_data["mlp"]["embed"], plot_data["mlp"]["lls"], label="Embed")
        plt.plot(layers, plot_data["mlp"]["lls"], label="(1/16)layers")
        plt.legend()
        plt.xlabel("params: hidden, embed, layers")
        plt.ylabel("Test Log-Likelihood")
        plt.title("MLP: LL vs hidden, embed, layers")
        plt.savefig(f"{out_file_path}mlp_ll_vs_3hps.png")
        plt.close()
    # MLP: LL vs FLOPs
    if len(plot_data["mlp"]["flops"]) > 0:
        plt.figure()
        plt.plot(plot_data["mlp"]["flops"], plot_data["mlp"]["lls"])
        plt.xlabel("Training FLOPs (approx)")
        plt.ylabel("Test Log-Likelihood")
        plt.title("MLP: Test LL vs Training FLOPs")
        plt.savefig(f"{out_file_path}mlp_ll_vs_flops.png")
        plt.close()


    # Attention: LL vs Heads 
    if len(plot_data["attn"]["heads"]) > 0:
        scale_factor = 16
        heads = [h*scale_factor for h in plot_data["attn"]["heads"]]   
        plt.figure()
        plt.plot(heads, plot_data["attn"]["lls"], label="(1/16)Number of Heads")
        plt.plot(plot_data["attn"]["embed"], plot_data["attn"]["lls"], label="Embed")
        plt.plot(plot_data["attn"]["contexts"], plot_data["attn"]["lls"], label="Context Length")
        plt.legend()
        plt.xlabel("params: heads, embed, context")
        plt.ylabel("Test Log-Likelihood")
        plt.title("Self-Attention: LL vs heads, embed, context")
        plt.savefig(f"{out_file_path}attention_ll_vs_3hps.png")
        plt.close()
    # Attention: LL vs FLOPs
    if len(plot_data["attn"]["flops"]) > 0:
        plt.figure()
        plt.plot(plot_data["attn"]["flops"], plot_data["attn"]["lls"])
        plt.xlabel("Training FLOPs (approx)")
        plt.ylabel("Test Log-Likelihood")
        plt.title("Self-Attention: Test LL vs Training FLOPs")
        plt.savefig(f"{out_file_path}attention_ll_vs_flops.png")
        plt.close()

    # Transformer: LL vs Layers
    if len(plot_data["transformer"]["layers"]) > 0:
        scale_factor = 16
        layers = [l*scale_factor for l in plot_data["transformer"]["layers"]]
        heads = [h*scale_factor for h in plot_data["transformer"]["heads"]]
        plt.figure()
        plt.plot(layers, plot_data["transformer"]["lls"], label="(1/16)*Number of Layers")
        plt.plot(heads, plot_data["transformer"]["lls"], label="(1/16)*Number of Heads")
        plt.plot(plot_data["transformer"]["embed"], plot_data["transformer"]["lls"], label="Embed")
        plt.legend()
        plt.xlabel("params: layers, heads, embed")
        plt.ylabel("Test Log-Likelihood")
        plt.title("Transformer: LL vs layers, heads, embed")
        plt.savefig(f"{out_file_path}transformer_ll_vs_3hps.png")
        plt.close()
    # Transformer: LL vs FLOPs
    if len(plot_data["transformer"]["flops"]) > 0:
        plt.figure()
        plt.plot(plot_data["transformer"]["flops"], plot_data["transformer"]["lls"])
        plt.xlabel("Training FLOPs (approx)")
        plt.ylabel("Test Log-Likelihood")
        plt.title("Transformer: Test LL vs Training FLOPs")
        plt.savefig(f"{out_file_path}transformer_ll_vs_flops.png")
        plt.close()

    #  LL vs FLOPs (Combined) 
    if len(plot_data["all_flops"]) > 0:
        flops, lls = zip(*plot_data["all_flops"])
        scatter_plot(
            flops,
            lls,
            xlabel="Training FLOPs (approx)",
            ylabel="Test Log-Likelihood",
            title="All Models: Test LL vs Training FLOPs",
            outfile=f"{out_file_path}all_lls_vs_flops.png"
        )
    print("All summary plots saved in results/")
    
    # Save best model details
    with open(f"{out_file_path}best.json","w") as f:
        json.dump({k:v for k,v in best.items() if k!="model"}, f, indent=4)
        
    # Generate HAMLET
    txt = generate_text(best["model"], stoi, itos, best["context"], prompt=prompt, steps=100)
    with open(f"{out_file_path}output.txt","w") as f:
        f.write(txt)

    print("\nBest HPs:", best)
    print("\nGenerated Text:\n", txt)

def main(out_file_path = "../report_src/tinyshakespeare_experiments/", dataset_path="../datasets/tiny_shakespeare/", hps_path="best_hyperparam.json", prompt="The history of machine learning begins"):
    os.makedirs(os.path.dirname(out_file_path), exist_ok=True)
    run_experiment(out_file_path = out_file_path, dataset_path=dataset_path, hps_path=hps_path, prompt=prompt)

if __name__ == "__main__":
    main(out_file_path = "../report_src/tinyshakespeare_experiments/", dataset_path="../datasets/tiny_shakespeare/", hps_path="best_hyperparam.json", prompt="The history of machine learning begins")
