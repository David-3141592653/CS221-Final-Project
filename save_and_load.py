"""
Original code in whole_code.py connects to drive via google collab
Here code is updated so it can work here on github
"""

import os
import torch

os.makedirs("AlphaConnects", exist_ok=True)

def save_net(net, optimizer, epoch):
    filename = f"AlphaConnects/AlphaConnect_epoch_{epoch}.pt"

    torch.save({
        "state_dict": net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch
    }, filename)

    print(f"Saved: {filename}")


def load_net(net, optimizer, net_filepath):
    checkpoint = torch.load(net_filepath, map_location=device)

    net.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    epoch = checkpoint["epoch"]

    print(f"Loaded {net_filepath}")
    print(f"Checkpoint epoch: {epoch}")

    return epoch

def load_net_for_play(net, net_filepath):
    checkpoint = torch.load(net_filepath, map_location=device)
    net.load_state_dict(checkpoint["state_dict"])
