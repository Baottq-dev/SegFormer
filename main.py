import os
import argparse
import time
from datetime import timedelta
from train import train
from test import test


def parse_args():
    parser = argparse.ArgumentParser(description="SegFormer for Polyp Segmentation")
    
    # Model parameters
    parser.add_argument('--variant', type=str, default='B1', choices=['B0', 'B1', 'B2', 'B3', 'B4', 'B5'],
                        help='SegFormer variant to use')
    parser.add_argument('--img_size', type=int, default=352, help='Input image size')
    parser.add_argument('--num_classes', type=int, default=1, help='Number of output classes')
    
    # General parameters
    parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'test', 'train_test'],
                        help='Mode to run: train, test, or train_test')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--val_interval', type=int, default=1, help='Validation interval')
    parser.add_argument('--save_interval', type=int, default=10, help='Save interval')
    
    # Testing parameters
    parser.add_argument('--checkpoint', type=str, default=None, 
                        help='Path to model checkpoint (default: output_dir/best_model.pth)')
    
    args = parser.parse_args()
    
    # Set default checkpoint path if not specified
    if args.checkpoint is None:
        args.checkpoint = os.path.join(args.output_dir, 'best_model.pth')
    
    return args


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Start timing
    start_time = time.time()
    
    # Run in specified mode
    if args.mode == 'train':
        train(args)
    elif args.mode == 'test':
        test(args)
    elif args.mode == 'train_test':
        train(args)
        test(args)
    
    # For train_test mode, report total time
    if args.mode == 'train_test':
        end_time = time.time()
        total_time = end_time - start_time
        hours, remainder = divmod(total_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        print(f"\n===== TOTAL EXECUTION TIME =====")
        print(f"Total train+test time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
        print(f"Total time (seconds): {total_time:.2f}s")
        
        with open(os.path.join(args.output_dir, 'total_time.txt'), 'w') as f:
            f.write(f"Total train+test time: {int(hours)}h {int(minutes)}m {int(seconds)}s\n")
            f.write(f"Total time (seconds): {total_time:.2f}s\n")


if __name__ == "__main__":
    main() 