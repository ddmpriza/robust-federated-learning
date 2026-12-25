import numpy as np
import torch
from torch.utils.data import Subset, TensorDataset, random_split
from torchvision import datasets, transforms

DATASETS = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
}

# Mean and standard deviation of the training pixels (after scaling to [0, 1])
NORMALIZATION = {
    "mnist": (0.1307, 0.3081),
    "fashion_mnist": (0.2860, 0.3530),
}

# Only the CNN uses normalized images; the MLP keeps the original [0, 1] pixels
def get_normalization(dataset, model):
    return NORMALIZATION[dataset] if model == "cnn" else None

def load_dataset(name, data_dir="./data"):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")

    dataset_class = DATASETS[name]
    transform = transforms.ToTensor()
    train_dataset = dataset_class(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = dataset_class(root=data_dir, train=False, download=True, transform=transform)

    return train_dataset, test_dataset

# Load the MNIST training and test datasets
def load_mnist(data_dir="./data"):
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    return train_dataset, test_dataset

# Split a dataset approximately equally across clients
def split_iid(dataset, num_clients):
    base_size = len(dataset) // num_clients
    split_sizes = [base_size] * num_clients                 # Creation of a list with the base size for each client
    split_sizes[-1] += len(dataset) - sum(split_sizes)      # Add any remaining samples to the last client
    client_datasets = random_split(dataset, split_sizes)
    return client_datasets

# Split a dataset into non-IID subsets for each client using Dirichlet distribution
def split_non_iid(dataset, num_clients, alpha=0.5):
    labels = np.array(dataset.targets)
    client_indices = [[] for client_id in range(num_clients)]       # Create a list with lists to hold the indices for each client
    for digit in range(10):
        class_indices = np.where(labels == digit)[0]                # Find the indices of all samples belonging to the current digit
        proportions = np.random.dirichlet([alpha] * num_clients)    # Calculate the proportions for each client using Dirichlet distribution
        split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)    # Calculate the split points for each client based on the proportions
                                                                                         # Cumsum calculates the cumulative sum of the proportions
                                                                                         # Then we multiply by the total number of samples for the current digit to get the split points
                                                                                         # The last client will receive any remaining samples
        class_splits = np.split(class_indices, split_points)        # Split the digit samples among clients
        for client_id, indices in enumerate(class_splits):
            client_indices[client_id].extend(indices.tolist())      # Add the assigned samples to each client

        
    client_datasets = [Subset(dataset, indices)                     # Create a dataset subset for each client
        for indices in client_indices
    ]

    return client_datasets

def get_label_distribution(client_dataset):
    distribution = [0] * 10

    for image, label in client_dataset:
        distribution[label] += 1

    return distribution

# Convert (a subset of) torchvision MNIST to in-memory tensors, so the images
# are converted only once instead of in every round
def to_tensor_dataset(base_dataset, subset=None, normalization=None):
    if subset is None:
        idx = torch.arange(len(base_dataset))
    else:
        idx = torch.as_tensor(subset.indices, dtype=torch.long)
    x = base_dataset.data[idx].float().div(255.0).unsqueeze(1)   # [n, 1, 28, 28], same scaling as ToTensor
    if normalization is not None:
        mean, std = normalization
        x = (x - mean) / std
    y = base_dataset.targets[idx].long()
    return TensorDataset(x, y)