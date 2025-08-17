import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import time
from datetime import timedelta

from segformer_model import SegFormer
from dataset import get_train_dataloader, get_test_dataloaders
from utils import DiceLoss, calculate_metrics


def train(args):
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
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
    model = model.to(device)
    
    # Setup loss functions
    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = DiceLoss()
    
    # Setup optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Setup learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs,
        eta_min=args.min_lr
    )
    
    # Get data loaders
    train_loader = get_train_dataloader(
        batch_size=args.batch_size,
        img_size=args.img_size
    )
    
    # Setup tensorboard
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, 'logs'))
    
    # Training loop
    best_dice = 0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch_idx, (images, masks) in enumerate(progress_bar):
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Calculate loss
            loss_bce = bce_loss(outputs, masks)
            loss_dice = dice_loss(torch.sigmoid(outputs), masks)
            loss = loss_bce + loss_dice
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Update progress bar
            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=f"{epoch_loss/(batch_idx+1):.4f}")
        
        # Update learning rate
        scheduler.step()
        
        # Log to tensorboard
        avg_loss = epoch_loss / len(train_loader)
        writer.add_scalar('training/loss', avg_loss, epoch)
        writer.add_scalar('training/learning_rate', scheduler.get_last_lr()[0], epoch)
        
        # Validation (using the first test dataset)
        if (epoch + 1) % args.val_interval == 0:
            test_loaders = get_test_dataloaders(batch_size=args.batch_size, img_size=args.img_size)
            first_test_dataset = list(test_loaders.keys())[0]
            test_loader = test_loaders[first_test_dataset]
            
            model.eval()
            val_dice = 0
            val_iou = 0
            
            with torch.no_grad():
                for images, masks in test_loader:
                    images = images.to(device)
                    masks = masks.to(device)
                    
                    outputs = model(images)
                    predictions = torch.sigmoid(outputs) > 0.5
                    
                    # Calculate metrics
                    batch_dice, batch_iou = calculate_metrics(predictions.float(), masks)
                    val_dice += batch_dice.item()
                    val_iou += batch_iou.item()
            
            val_dice /= len(test_loader)
            val_iou /= len(test_loader)
            
            # Log to tensorboard
            writer.add_scalar(f'validation/{first_test_dataset}/dice', val_dice, epoch)
            writer.add_scalar(f'validation/{first_test_dataset}/iou', val_iou, epoch)
            
            print(f"Validation - Dice: {val_dice:.4f}, IoU: {val_iou:.4f}")
            
            # Save best model
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pth'))
                print(f"New best model saved with Dice: {best_dice:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_dice': best_dice
            }, os.path.join(args.output_dir, f'checkpoint_epoch{epoch+1}.pth'))
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(args.output_dir, 'final_model.pth'))
    writer.close()
    
    # Calculate and print total training time
    end_time = time.time()
    total_time = end_time - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\nTotal training time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
    print(f"Total training time (seconds): {total_time:.2f}s")
    
    # Save training time to file
    with open(os.path.join(args.output_dir, 'training_time.txt'), 'w') as f:
        f.write(f"Total training time: {int(hours)}h {int(minutes)}m {int(seconds)}s\n")
        f.write(f"Total training time (seconds): {total_time:.2f}s\n")
        f.write(f"Number of epochs: {args.epochs}\n")
        f.write(f"Time per epoch: {(total_time/args.epochs):.2f}s\n")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SegFormer Training")
    
    # Model parameters
    parser.add_argument('--variant', type=str, default='B1', choices=['B0', 'B1', 'B2', 'B3', 'B4', 'B5'],
                        help='SegFormer variant to use')
    parser.add_argument('--img_size', type=int, default=352, help='Input image size')
    parser.add_argument('--num_classes', type=int, default=1, help='Number of output classes')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    
    # Logging and checkpointing
    parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    parser.add_argument('--val_interval', type=int, default=1, help='Validation interval')
    parser.add_argument('--save_interval', type=int, default=100, help='Save interval')
    
    args = parser.parse_args()
    train(args) 