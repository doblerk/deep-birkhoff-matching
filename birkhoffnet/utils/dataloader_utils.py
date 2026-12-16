from torch_geometric.loader import DataLoader
from birkhoffnet.utils.data_utils import ged_matrix_to_dict
from birkhoffnet.datasets.graph_dataset import GraphDataset
from birkhoffnet.datasets.siamese_dataset import SiameseDataset
from birkhoffnet.datasets.triplet_dataset import TripletDataset


class DataLoaders:
    def __init__(self, dataset, train_indices, val_indices, test_indices, ged_matrix):
        # norm_ged_matrix = torch.exp(-ged_matrix) # -> range (0, 1] ?
        self.graph_loader = self._create_graph_loader(dataset)
        self.triplet_loader = self._create_triplet_loader(dataset, train_indices, ged_matrix)
        self.train_loader, self.val_loader, self.test_loader = self._create_siamese_loaders(dataset, train_indices, val_indices, test_indices, ged_matrix)
        self.graph_train_loader, self.graph_val_loader, self.graph_test_loader = self._create_graph_classification_loaders(dataset, train_indices, val_indices, test_indices)
    
    def _create_graph_loader(self, dataset):
        graph_dataset = GraphDataset(dataset)
        return DataLoader(graph_dataset, batch_size=len(dataset), shuffle=False)

    def _create_triplet_loader(self, dataset, train_indices, ged_matrix):
        # triplet_train = TripletDataset(dataset, train_indices, ged_matrix_to_dict(ged_matrix), k=int(len(train_indices) * 0.4))
        triplet_train = TripletDataset(dataset, train_indices, ged_matrix, k_pos=10, k_neg=100)
        return DataLoader(triplet_train, batch_size=512, shuffle=True, num_workers=4)

    def _create_siamese_loaders(self, dataset, train_indices, val_indices, test_indices, ged_matrix):
        siamese_train = SiameseDataset(dataset, ged_matrix, pair_mode='train', train_indices=train_indices)
        siamese_val = SiameseDataset(dataset, ged_matrix, pair_mode='val', val_indices=val_indices)
        siamese_test = SiameseDataset(dataset, ged_matrix, pair_mode='test', train_indices=train_indices, test_indices=test_indices)
        return (
            DataLoader(siamese_train, batch_size=len(siamese_train), shuffle=True, num_workers=4),
            DataLoader(siamese_val, batch_size=2048, shuffle=False, num_workers=4),
            DataLoader(siamese_test, batch_size=2048, shuffle=False, num_workers=4)
        )

    def _create_graph_classification_loaders(self, dataset, train_indices, val_indices, test_indices):
        train_dataset = [dataset[i] for i in train_indices]
        val_dataset = [dataset[i] for i in val_indices]
        test_dataset = [dataset[i] for i in test_indices]

        return (
            DataLoader(train_dataset, batch_size=512, shuffle=True, num_workers=4),
            DataLoader(val_dataset, batch_size=1024, shuffle=False, num_workers=4),
            DataLoader(test_dataset,batch_size=1024,shuffle=False,num_workers=4)
        )