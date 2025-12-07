import segmentation_models_pytorch as smp

def get_model(model_name="unet", num_classes=7, encoder="resnet34"):
    if model_name == "unet":
        return smp.Unet(encoder_name=encoder, in_channels=3, classes=num_classes)
    if model_name == "deeplab":
        return smp.DeepLabV3Plus(encoder_name=encoder, in_channels=3, classes=num_classes)
    if model_name == "fpn":
        return smp.FPN(encoder_name=encoder, in_channels=3, classes=num_classes)
    raise ValueError(f"Modèle inconnu: {model_name}")
