import os
import pickle
import torch
from torch_geometric.data import Dataset

class MultimodalQADataset(Dataset):
    """
    PyTorch Geometric Dataset for MultimodalQA.
    Compatible with G-Retriever architecture.
    """
    
    def __init__(self, root='dataset/multimodalqa/processed', split='train'):
        self.root = root
        self.split = split
        self.graph_type = 'heterogeneous'  # Required by G-Retriever
        
        # Load preprocessed data
        data_file = os.path.join(root, f'multimodalqa_{split}.pkl')
        with open(data_file, 'rb') as f:
            self.data_list = pickle.load(f)
        
        # Define prompt (following G-Retriever format)
        self.prompt = (
            "You are given a multimodal knowledge graph containing text, tables, and images. "
            "Based on the provided graph context, answer the following question accurately.\n\n"
            "Question: {question}\n"
            "Graph Context: {graph_desc}\n"
            "Answer:"
        )
        
        super().__init__(root)
    
    def len(self):
        return len(self.data_list)
    
    def get(self, idx):
        """Return a single graph data object"""
        data = self.data_list[idx]
        
        # Add label (answer) for training
        if hasattr(data, 'answers') and len(data.answers) > 0:
            # Use first answer as label
            data.label = data.answers[0]['answer'] if isinstance(data.answers[0], dict) else data.answers[0]
        else:
            data.label = ""
        
        return data
    
    def get_idx_split(self):
        """Return train/val/test splits (required by G-Retriever)"""
        if self.split == 'train':
            return {'train': list(range(len(self))), 'val': [], 'test': []}
        elif self.split == 'dev':
            return {'train': [], 'val': list(range(len(self))), 'test': []}
        else:  # test
            return {'train': [], 'val': [], 'test': list(range(len(self)))}
