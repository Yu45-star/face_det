import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset_glasses import GlassesDataset
from model import GlassesClassifier

if __name__ == "__main__":
    # Transform
    train_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(0.5),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    val_tf =transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    # Dataset
    root = "data/CelebA/Img/img_align_celeba"
    attr_file = "data/CelebA/Anno/list_attr_celeba.txt"
    split_file = "data/CelebA/Eval/list_eval_partition.txt"

    train_data = GlassesDataset(root, attr_file, split_file, split="train", transform=train_tf)
    val_data = GlassesDataset(root, attr_file, split_file, split="train", transform=train_tf)

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False, num_workers=4)

    print("Train samples:", len(train_data))
    print("Val samples:", len(val_data))

    # Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GlassesClassifier(num_classes=2).to(device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    epochs = 5

    for epoch in range(epochs):
        model.train()
        total, correct, loss_sum = 0, 0, 0

        for img, label in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            img, label = img.to(device), label.to(device)

            logits = model(img)
            loss = criterion(logits, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == label).sum().item()

            total += label.size(0)

        print(f"Train: loss={loss_sum/len(train_loader):.4f}, acc={correct/total:.4f}")

        # eval

        model.eval()
        total, correct = 0, 0

        with torch.no_grad():
            for img, label in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
                img, label = img.to(device), label.to(device)
                logits = model(img)
                pred = logits.argmax(dim=1)
                correct += (pred == label).sum().item()
                total += label.size(0)

        print(f"Val: acc={correct/total:.4f}")

    torch.save(model.state_dict(), "glasses_cls.pth")
    print("Model saved ✔")
