import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
import numpy as np
import random
import os

# --- 1. reproducibility setup ---
def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --- 2. model definition ---
# untrained conv layers will still transform mnist into linearly separable features
class RandomCNNFeatures(nn.Module):
    def __init__(self):
        super(RandomCNNFeatures, self).__init__()
        # mnist is 1x28x28
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # math for linear layer input:
        # input: 28x28
        # conv1 (same padding) -> 28x28 -> pool -> 14x14
        # conv2 (same padding) -> 14x14 -> pool -> 7x7
        # flattened size: 32 channels * 7 * 7 = 1568
        self.fc = nn.Linear(32 * 7 * 7, 128)

    def forward(self, x):
        # layer 1
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)

        # layer 2
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)

        # flatten
        x = x.view(x.size(0), -1)

        # return 128-dim random projection of conv features for linear classifier
        features = F.relu(self.fc(x))
        return features

def get_features_and_labels(loader, model, device):
    all_features = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            # pass through untrained network
            output = model(data)
            all_features.append(output.cpu().numpy())
            all_labels.append(target.numpy())

    return np.concatenate(all_features), np.concatenate(all_labels)

def main():
    set_seed(42)

    # --- 3. data loading ---
    BATCH_SIZE = 128
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- 4. feature extraction ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RandomCNNFeatures().to(device)

    print(f"model initialized on {device}. extracting features...")

    # extract for train and test
    X_train, y_train = get_features_and_labels(train_loader, model, device)
    X_test, y_test = get_features_and_labels(test_loader, model, device)

    print(f"train features shape: {X_train.shape}")  # should be (60000, 128)
    print(f"test features shape: {X_test.shape}")    # should be (10000, 128)

    # --- 5. train linear svm ---
    # use LinearSVC for speed on large datasets compared to SVC(kernel='linear')
    print("training linear svm...")
    clf = LinearSVC(dual="auto", max_iter=1000)
    clf.fit(X_train, y_train)

    # --- 6. deliverables ---
    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)

    print(f"svm training accuracy: {train_acc*100:.2f}%")
    print(f"svm test accuracy: {test_acc*100:.2f}%")
    # ~85-90% accuracy on random features demonstrates inductive bias of conv architecture

if __name__ == "__main__":
    main()
