import yaml, os, random
import numpy as np
import mlflow
import typer
from .dataset import SegmentationDataset
from .model import get_model
from .train_core import run_training
import albumentations as A
from albumentations.pytorch import ToTensorV2

app = typer.Typer(add_completion=False)

def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

@app.command()
def main(config: str = "configs/train_config.yaml"):
    with open(config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs("outputs", exist_ok=True)

    set_seed(cfg.get('seed', 1337))

    # MLflow
    mlcfg_path = "configs/mlflow_config.yaml"
    if os.path.exists(mlcfg_path):
        with open(mlcfg_path) as f:
            mlcfg = yaml.safe_load(f)
        mlflow.set_tracking_uri(mlcfg.get('tracking_uri','http://localhost:5000'))
        mlflow.set_experiment(mlcfg.get('experiment_name','segmentation_v1'))

    # Transforms
    H, W = cfg['data']['image_size']
    train_tf = A.Compose([A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=0.2), A.Resize(H,W), ToTensorV2()])
    val_tf   = A.Compose([A.Resize(H,W), ToTensorV2()])

    train_ds = SegmentationDataset(cfg['data']['train_images'], cfg['data']['train_masks'], transforms=train_tf)
    val_ds   = SegmentationDataset(cfg['data']['val_images'],   cfg['data']['val_masks'],   transforms=val_tf)

    model = get_model(cfg['model']['name'], cfg['model']['num_classes'], cfg['model']['encoder'])

    with mlflow.start_run():
        mlflow.log_params({
            'epochs': cfg['train']['epochs'],
            'lr': cfg['train']['lr'],
            'batch_size': cfg['train']['batch_size'],
            'model': cfg['model']['name'],
            'encoder': cfg['model']['encoder'],
            'img_size': cfg['data']['image_size'],
        })
        run_training(model, train_ds, val_ds, cfg)

if __name__ == "__main__":
    app()
