from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
import torch
from model import Resnet18
from loss import CrossEntropyLoss
from dataset import BoldClassifyDataset

# transforms
transform = Compose([
            Resize((224,224)),
            ToTensor(),
            Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010],
            )
])

#dataloader
train_set = BoldClassifyDataset('bold-dataset', transform=transform)
val_set = BoldClassifyDataset('bold-dataset', transform=transform)
train_loader = DataLoader(train_set, batch_size=2, shuffle=True)
val_loader = DataLoader(val_set, batch_size=2, shuffle=False)

#model, loss and optimizer
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Resnet18(num_classes=2, weight_path='resnet18-f37072fd.pth')
criterion = CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.005, weight_decay = 0.001, momentum = 0.9)  

#train loop
total_step = len(train_loader)
num_epochs = 10
for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(train_loader):  
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print ('Epoch [{}/{}], Loss: {:.4f}' 
                    .format(epoch+1, num_epochs, loss.item()))

    #Validation
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            predicted = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            del images, labels, outputs

        print('Accuracy of the network on the {} validation images: {} %'.format(5000, 100 * correct / total))