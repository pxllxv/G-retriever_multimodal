import os
import json
import gzip
import torch
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from torch_geometric.data import Data
import pickle
from collections import defaultdict
from PIL import Image
import clip

class MultimodalQAPreprocessor:
    """
    Converts MultimodalQA dataset into graph structure for G-Retriever.
    
    Graph Construction Strategy:
    - Nodes: Question, Text paragraphs, Table cells, Images
    - Edges: Entity co-occurrence, semantic similarity, support relations
    """
    
    def __init__(self, data_dir='dataset/multimodalqa', output_dir='dataset/multimodalqa/processed'):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Load embedding models
        print("Loading embedding models...")
        self.text_encoder = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        
        # Load context databases
        print("Loading context databases...")
        self.texts = self._load_jsonl(f'{data_dir}/texts.jsonl')
        self.tables = self._load_jsonl(f'{data_dir}/tables.jsonl')
        self.images = self._load_jsonl(f'{data_dir}/images.jsonl')
        
        # Create ID mappings
        self.text_map = {item['id']: item for item in self.texts}
        self.table_map = {item['id']: item for item in self.tables}
        self.image_map = {item['id']: item for item in self.images}
        
    def _load_jsonl(self, filepath):
        """Load jsonl or jsonl.gz file"""
        data = []
        open_fn = gzip.open if filepath.endswith('.gz') else open
        with open_fn(filepath, 'rt', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
        return data
    
    def _build_graph_for_question(self, qa_item):
        """
        Build heterogeneous graph for a single question.
        
        Returns:
            Data: PyG Data object with nodes, edges, node features
        """
        node_features = []
        node_texts = []
        node_types = []  # 0: question, 1: text, 2: table, 3: image
        edge_index = []
        edge_types = []  # 0: semantic, 1: entity_link, 2: support
        
        # Node 0: Question
        question_text = qa_item['question']
        question_emb = self.text_encoder.encode(question_text, convert_to_tensor=True)
        node_features.append(question_emb.cpu().numpy())
        node_texts.append(question_text)
        node_types.append(0)
        question_idx = 0
        
        node_id_map = {}  # Maps (doc_id, part) to node index
        current_idx = 1
        
        # Get relevant contexts from metadata
        metadata = qa_item.get('metadata', {})
        text_doc_ids = metadata.get('text_doc_ids', [])
        table_id = metadata.get('table_id', None)
        image_doc_ids = metadata.get('image_doc_ids', [])
        
        # Add text nodes
        for doc_id in text_doc_ids:
            if doc_id in self.text_map:
                text_item = self.text_map[doc_id]
                text_content = text_item['text']
                text_emb = self.text_encoder.encode(text_content, convert_to_tensor=True)
                
                node_features.append(text_emb.cpu().numpy())
                node_texts.append(text_content)
                node_types.append(1)
                node_id_map[(doc_id, 'text')] = current_idx
                
                # Edge: question -> text (semantic similarity)
                edge_index.append([question_idx, current_idx])
                edge_types.append(0)
                
                current_idx += 1
        
        # Add table nodes (table rows as nodes)
        if table_id and table_id in self.table_map:
            table_item = self.table_map[table_id]
            table_rows = table_item['table']['table_rows']
            header = table_item['table']['header']
            
            # Create table row nodes
            for row_idx, row in enumerate(table_rows):
                row_text = " | ".join([cell['text'] for cell in row])
                row_emb = self.text_encoder.encode(row_text, convert_to_tensor=True)
                
                node_features.append(row_emb.cpu().numpy())
                node_texts.append(f"Table row: {row_text}")
                node_types.append(2)
                node_id_map[(table_id, f'row_{row_idx}')] = current_idx
                
                # Edge: question -> table row
                edge_index.append([question_idx, current_idx])
                edge_types.append(0)
                
                current_idx += 1
        
        # Add image nodes
        for doc_id in image_doc_ids:
            if doc_id in self.image_map:
                image_item = self.image_map[doc_id]
                image_path = f"{self.data_dir}/images/{image_item['path']}"
                
                # Get CLIP embedding for image
                if os.path.exists(image_path):
                    try:
                        image = Image.open(image_path).convert('RGB')
                        image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
                        with torch.no_grad():
                            image_emb = self.clip_model.encode_image(image_input)
                        
                        # Project to same dimension as text embeddings (768)
                        image_emb_projected = torch.nn.functional.adaptive_avg_pool1d(
                            image_emb.unsqueeze(1), 768
                        ).squeeze().cpu().numpy()
                        
                        node_features.append(image_emb_projected)
                        node_texts.append(f"Image: {image_item['title']}")
                        node_types.append(3)
                        node_id_map[(doc_id, 'image')] = current_idx
                        
                        # Edge: question -> image
                        edge_index.append([question_idx, current_idx])
                        edge_types.append(0)
                        
                        current_idx += 1
                    except Exception as e:
                        print(f"Error loading image {image_path}: {e}")
        
        # Add cross-modal edges based on supporting context
        supporting_context = qa_item.get('supporting_context', [])
        for support in supporting_context:
            doc_id = support['doc_id']
            doc_part = support['doc_part']
            
            if (doc_id, doc_part) in node_id_map:
                support_idx = node_id_map[(doc_id, doc_part)]
                # Mark as support edge
                edge_index.append([question_idx, support_idx])
                edge_types.append(2)
        
        # Add inter-context edges (between text, table, image based on semantic similarity)
        # This creates the graph structure
        for i in range(1, len(node_features)):
            for j in range(i + 1, len(node_features)):
                # Calculate cosine similarity
                sim = np.dot(node_features[i], node_features[j]) / (
                    np.linalg.norm(node_features[i]) * np.linalg.norm(node_features[j])
                )
                
                # Add edge if similarity > threshold
                if sim > 0.6:
                    edge_index.append([i, j])
                    edge_index.append([j, i])  # Undirected
                    edge_types.extend([1, 1])
        
        # Convert to PyG Data format
        x = torch.tensor(np.array(node_features), dtype=torch.float)
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        
        # Create graph data
        data = Data(
            x=x,
            edge_index=edge_index,
            node_texts=node_texts,
            node_types=torch.tensor(node_types, dtype=torch.long),
            edge_types=torch.tensor(edge_types, dtype=torch.long),
            question=question_text,
            answers=qa_item.get('answers', []),
            qid=qa_item['qid']
        )
        
        return data
    
    def process_split(self, split='train'):
        """Process train/dev/test split"""
        print(f"Processing {split} split...")
        
        # Load QA data
        qa_file = f'{self.data_dir}/MultiModalQA_{split}.jsonl'
        qa_data = self._load_jsonl(qa_file)
        
        processed_graphs = []
        for qa_item in tqdm(qa_data, desc=f'Processing {split}'):
            try:
                graph_data = self._build_graph_for_question(qa_item)
                processed_graphs.append(graph_data)
            except Exception as e:
                print(f"Error processing {qa_item['qid']}: {e}")
                continue
        
        # Save processed data
        output_file = f'{self.output_dir}/multimodalqa_{split}.pkl'
        with open(output_file, 'wb') as f:
            pickle.dump(processed_graphs, f)
        
        print(f"Saved {len(processed_graphs)} graphs to {output_file}")
        return processed_graphs

if __name__ == '__main__':
    preprocessor = MultimodalQAPreprocessor()
    
    # Process all splits
    preprocessor.process_split('train')
    preprocessor.process_split('dev')
    preprocessor.process_split('test')
    
    print("Preprocessing complete!")
