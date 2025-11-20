from torch.utils.data import Dataset
from pathlib import Path
import cv2
from PIL import Image

class BoldClassifyDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        data_path = Path(data_dir)
        image_paths = [str(image) for image in data_path.rglob("*.png")]
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = 1 if 'BOLD' in image_path else 0
        return image, label
