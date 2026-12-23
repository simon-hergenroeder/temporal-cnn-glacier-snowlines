"""
model.py

U-Net for the snow/ice segmentation with a ResNet encoder pre-trained on ImageNet
(segmentation_models_pytorch).
"""

import segmentation_models_pytorch as smp


def build_model(in_channels=1, num_classes=2, encoder_name="resnet34"):
    """
    U-Net with a pre-trained ResNet encoder.

    Parameters
    ----------
    in_channels  : number of input channels (1 = NSIR of the current scene only;
                   3 or 7 with temporal context, see src.dataset)
    num_classes  : number of output classes (2 = ice/snow; 3 = ice/bright snow/dark snow)
    encoder_name : backbone; resnet34 is a good compromise between size and capacity
                   for small to medium data sets

    Returns
    -------
    torch.nn.Module
    """
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights="imagenet",   # transfer learning: start from pre-trained weights
        in_channels=in_channels,
        classes=num_classes,
    )
