import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import time
from datetime import timedelta

from segformer_model import SegFormer
from dataset import get_test_dataloaders
from utils import calculate_metrics


def evaluate(model, dataloader, device, save_dir=None, dataset_name=None):
    """Evaluate model on a test dataset"""
    model.eval()
    
    dice_scores = []
    iou_scores = []
    precision_scores = []
    recall_scores = []
    specificity_scores = []
    accuracy_scores = []
    
    # Create directory to save visualizations
    if save_dir and dataset_name:
        vis_dir = os.path.join(save_dir, dataset_name)
        os.makedirs(vis_dir, exist_ok=True)
    
    with torch.no_grad():
        for i, (images, masks) in enumerate(tqdm(dataloader, desc=f"Evaluating {dataset_name}")):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            predictions = torch.sigmoid(outputs) > 0.5
            
            # Calculate metrics
            dice, iou = calculate_metrics(predictions.float(), masks)
            dice_scores.append(dice.item())
            iou_scores.append(iou.item())
            
            # Calculate additional metrics
            pred_flat = (predictions.cpu().numpy().flatten() > 0.5).astype(np.int32)
            mask_flat = (masks.cpu().numpy().flatten() > 0.5).astype(np.int32)

            tn, fp, fn, tp = confusion_matrix(mask_flat, pred_flat, labels=[0, 1]).ravel()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            accuracy = (tp + tn) / (tp + tn + fp + fn)
            
            precision_scores.append(precision)
            recall_scores.append(recall)
            specificity_scores.append(specificity)
            accuracy_scores.append(accuracy)
            
            # Save some example predictions
            if save_dir and dataset_name and i < 10:
                for b in range(min(4, images.size(0))):
                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    
                    # Original image
                    img = images[b].cpu().permute(1, 2, 0).numpy()
                    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                    img = np.clip(img, 0, 1)
                    axes[0].imshow(img)
                    axes[0].set_title('Original Image', pad=10)
                    axes[0].axis('off')
                    
                    # Ground truth mask
                    axes[1].imshow(masks[b, 0].cpu().numpy(), cmap='gray')
                    axes[1].set_title('Ground Truth', pad=10)
                    axes[1].axis('off')
                    
                    # Prediction
                    axes[2].imshow(predictions[b, 0].cpu().numpy(), cmap='gray')
                    axes[2].set_title(f'Prediction (Dice: {dice_scores[-1]:.4f})', pad=10)
                    axes[2].axis('off')
                    
                    plt.tight_layout()
                    plt.savefig(os.path.join(vis_dir, f'sample_{i}_{b}.png'))
                    plt.close()
    
    # Calculate average metrics
    avg_dice = np.mean(dice_scores)
    avg_iou = np.mean(iou_scores)
    avg_precision = np.mean(precision_scores)
    avg_recall = np.mean(recall_scores)
    avg_specificity = np.mean(specificity_scores)
    avg_accuracy = np.mean(accuracy_scores)
    
    metrics = {
        'dice': avg_dice,
        'iou': avg_iou,
        'precision': avg_precision,
        'recall': avg_recall,
        'specificity': avg_specificity,
        'accuracy': avg_accuracy
    }
    
    return metrics


def test(args):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Start timing
    start_time = time.time()
    
    # Create model
    model = SegFormer(
        img_size=args.img_size,
        num_classes=args.num_classes,
        variant=args.variant
    )
    
    # Load model weights
    checkpoint_path = args.checkpoint
    if not os.path.isfile(checkpoint_path):
        checkpoint_path = os.path.join(args.output_dir, 'best_model.pth')
    
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    print(f"Loaded model from {checkpoint_path}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Get test dataloaders
    test_loaders = get_test_dataloaders(
        batch_size=args.batch_size,
        img_size=args.img_size
    )
    
    # Evaluate on each test dataset
    all_results = {}
    for dataset_name, dataloader in test_loaders.items():
        print(f"\nEvaluating on {dataset_name}...")
        metrics = evaluate(
            model=model, 
            dataloader=dataloader, 
            device=device,
            save_dir=args.output_dir,
            dataset_name=dataset_name
        )
        
        all_results[dataset_name] = metrics
        
        # Print metrics
        print(f"Results on {dataset_name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")
    
    # Save results to file
    with open(os.path.join(args.output_dir, 'test_results.txt'), 'w') as f:
        for dataset_name, metrics in all_results.items():
            f.write(f"Results on {dataset_name}:\n")
            for metric_name, value in metrics.items():
                f.write(f"  {metric_name}: {value:.4f}\n")
            f.write("\n")
    
    print(f"\nResults saved to {os.path.join(args.output_dir, 'test_results.txt')}")
    
    # Calculate and print total testing time
    end_time = time.time()
    total_time = end_time - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\nTotal testing time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
    print(f"Total testing time (seconds): {total_time:.2f}s")
    
    # Append testing time to results file
    with open(os.path.join(args.output_dir, 'test_results.txt'), 'a') as f:
        f.write(f"\nTesting Information:\n")
        f.write(f"Total testing time: {int(hours)}h {int(minutes)}m {int(seconds)}s\n")
        f.write(f"Total testing time (seconds): {total_time:.2f}s\n")
        f.write(f"Average time per dataset: {(total_time/len(all_results)):.2f}s\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SegFormer Testing")
    
    # Model parameters
    parser.add_argument('--variant', type=str, default='B1', choices=['B0', 'B1', 'B2', 'B3', 'B4', 'B5'],
                        help='SegFormer variant to use')
    parser.add_argument('--img_size', type=int, default=352, help='Input image size')
    parser.add_argument('--num_classes', type=int, default=1, help='Number of output classes')
    
    # Testing parameters
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--checkpoint', type=str, default='output/best_model.pth', 
                        help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='outputTest', help='Output directory')
    
    args = parser.parse_args()
    test(args) 