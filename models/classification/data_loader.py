import torch.utils.data as D


class DataListTrain(D.Dataset):
    def __init__(self, data):
        self.X = [d["context"] for d in data]
        self.Y = [d["label"] for d in data]

    def __getitem__(self, index):
        return self.X[index], self.Y[index]

    def __len__(self):
        return len(self.X)


class DataListTest(D.Dataset):
    def __init__(self, data):
        self.X = [d["context"] for d in data]

    def __getitem__(self, index):
        return self.X[index]

    def __len__(self):
        return len(self.X)
