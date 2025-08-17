import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class PolypDataset(Dataset):
    """Dataset for polyp segmentation"""
    def __init__(self, img_dir, mask_dir, transform=None, target_size=(352, 352)):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.target_size = target_size
        
        # Get image filenames
        self.img_files = sorted(os.listdir(self.img_dir))
        
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        mask_path = os.path.join(self.mask_dir, self.img_files[idx])
        
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # Convert mask to grayscale
        
        # Resize to target size
        image = image.resize(self.target_size, Image.BILINEAR)
        mask = mask.resize(self.target_size, Image.NEAREST)
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        else:
            # Default transformation
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                     std=[0.229, 0.224, 0.225])
            ])
            image = transform(image)
        
        # Convert mask to tensor
        mask = torch.from_numpy(np.array(mask)).float() / 255.0
        mask = mask.unsqueeze(0)  # Add channel dimension
        
        return image, mask


def get_train_dataloader(batch_size=8, img_size=352):
    """Get training data loader"""
    train_img_dir = 'Data/TrainDataset/image'
    train_mask_dir = 'Data/TrainDataset/mask'
    
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = PolypDataset(
        img_dir=train_img_dir, 
        mask_dir=train_mask_dir, 
        transform=transform,
        target_size=(img_size, img_size)
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True
    )
    
    return train_loader


def get_test_dataloaders(batch_size=16, img_size=352):
    """Get test data loaders for all test datasets"""
    test_datasets = ['CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir']
    test_loaders = {}
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
    
    for dataset_name in test_datasets:
        img_dir = f'Data/TestDataset/{dataset_name}/images'
        mask_dir = f'Data/TestDataset/{dataset_name}/masks'
        
        test_dataset = PolypDataset(
            img_dir=img_dir, 
            mask_dir=mask_dir, 
            transform=transform,
            target_size=(img_size, img_size)
        )
        
        test_loader = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=2,
            pin_memory=True
        )
        
        test_loaders[dataset_name] = test_loader
    
    return test_loaders 