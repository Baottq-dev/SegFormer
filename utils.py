import torch
import torch.nn as nn
import numpy as np


class DiceLoss(nn.Module):
    """Dice loss for segmentation tasks"""
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        
    def forward(self, pred, target):
        # Flatten the tensors
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Calculate intersection
        intersection = (pred_flat * target_flat).sum()
        
        # Calculate Dice coefficient
        dice = (2. * intersection + self.smooth) / (pred_flat.sum() + target_flat.sum() + self.smooth)
        
        # Return Dice loss
        return 1 - dice


def calculate_metrics(pred, target, smooth=1e-6):
    """Calculate Dice coefficient and IoU for segmentation tasks"""
    # Flatten the tensors
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    # Calculate intersection
    intersection = (pred_flat * target_flat).sum()
    
    # Calculate union
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    # Calculate Dice coefficient and IoU
    dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    iou = (intersection + smooth) / (union + smooth)
    
    return dice, iou


def remap_mask(mask):
    """Remap a mask from multiple values to binary mask"""
    return (mask > 0).float()


def create_visual_grid(images, masks, preds, num_samples=4):
    """Create a visual grid of images, masks, and predictions for visualization"""
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import ImageGrid
    
    batch_size = images.size(0)
    n_samples = min(num_samples, batch_size)
    
    fig = plt.figure(figsize=(12, 4 * n_samples))
    grid = ImageGrid(fig, 111, nrows_ncols=(n_samples, 3), axes_pad=0.3)
    
    for i in range(n_samples):
        # Denormalize image
        img = images[i].cpu().permute(1, 2, 0).numpy()
        img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img = np.clip(img, 0, 1)
        
        # Get mask and prediction
        mask = masks[i, 0].cpu().numpy()
        pred = preds[i, 0].cpu().numpy()
        
        # Plot image
        grid[i*3].imshow(img)
        grid[i*3].set_title('Image')
        grid[i*3].axis('off')
        
        # Plot mask
        grid[i*3+1].imshow(mask, cmap='gray')
        grid[i*3+1].set_title('Ground Truth')
        grid[i*3+1].axis('off')
        
        # Plot prediction
        grid[i*3+2].imshow(pred, cmap='gray')
        grid[i*3+2].set_title('Prediction')
        grid[i*3+2].axis('off')
    
    plt.tight_layout()
    return fig 