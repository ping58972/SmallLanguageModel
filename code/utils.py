
import torch
import csv
import matplotlib.pyplot as plt
import os
# Scheduler, Logging, FLOPs, Plotting
def create_scheduler(opt, sched_type, epochs):
    if sched_type == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0)
    if sched_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    raise ValueError("Unknown scheduler")

def record_csv(path, row, header=None):
    write_header = (not os.path.exists(path))
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header and header:
            w.writerow(header)
        w.writerow(row)

def plot_curve(values, name, out_file_path):
    plt.figure()
    plt.plot(values)
    plt.title(name)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.savefig(f"{out_file_path}{name}.png")
    plt.close()

def estimate_flops(model, T):
    total = sum(p.numel() for p in model.parameters())
    return total * T  

def scatter_plot(x, y, xlabel, ylabel, title, outfile):
    plt.figure()
    plt.scatter(x, y)
    plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.savefig(outfile)
    plt.close()


def bar_plot(labels, values, xlabel, ylabel, title, outfile):
    plt.figure()
    plt.bar(labels, values)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.savefig(outfile)
    plt.close()
