import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import mlflow
from .metrics import compute_mean_iou
from .utils import save_checkpoint

def run_training(model, train_ds, val_ds, cfg):
    device = cfg.get('device','cuda')
    epochs = cfg['train']['epochs']
    batch_size = cfg['train']['batch_size']
    lr = cfg['train']['lr']

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = model.to(device)
    crit = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best = 0.0
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {ep+1}/{epochs}"):
            imgs, masks = imgs.to(device), masks.to(device)
            opt.zero_grad()
            out = model(imgs)
            loss = crit(out, masks)
            loss.backward()
            opt.step()
            tot += loss.item()

        model.eval()
        miou = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                out = model(imgs)
                miou += compute_mean_iou(out, masks)
        miou /= len(val_loader)

        mlflow.log_metric("train_loss", tot/len(train_loader), step=ep)
        mlflow.log_metric("val_miou", miou, step=ep)

        if miou > best:
            best = miou
            path = save_checkpoint(model, "outputs/best_model.pth")
            mlflow.log_artifact(path)
