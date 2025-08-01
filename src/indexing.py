import os
import numpy as np
import faiss


class FaceIndexing:
    """Simplified FAISS indexing module for face recognition."""

    def __init__(self, embedding_dim=512, index_dir='data/index',
                 dataset_name='attendance', ivf_threshold=500):
        """
        Initialize face indexing module.

        Args:
            embedding_dim: Dimension of embeddings (512 for InceptionResnetV1)
            index_dir: Directory to save index files
            dataset_name: Name of dataset
            ivf_threshold: Threshold to decide between Flat IP and IVF
        """
        self.embedding_dim = embedding_dim
        self.index_dir = index_dir
        self.dataset_name = dataset_name
        self.ivf_threshold = ivf_threshold

        self.index = None
        self.labels = []

        os.makedirs(self.index_dir, exist_ok=True)

    def _create_flat_ip_index(self):
        """Create Flat Inner Product index for small datasets."""
        return faiss.IndexFlatIP(self.embedding_dim)

    def _create_ivf_index(self, num_vectors):
        """Create IVF index for large datasets."""
        nlist = min(int(np.sqrt(num_vectors)), 1000)
        quantizer = faiss.IndexFlatIP(self.embedding_dim)
        index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist,
                                  faiss.METRIC_INNER_PRODUCT)
        return index

    def update_ivf_threshold(self, new_threshold):
        """
        Update IVF threshold.

        Args:
            new_threshold: New threshold value
        """
        self.ivf_threshold = max(100, int(new_threshold))

    def build_index(self, embeddings, labels):
        """
        Build index from embeddings and labels.

        Args:
            embeddings: numpy array of shape (N, embedding_dim)
            labels: numpy array of shape (N,)

        Returns:
            tuple: (success: bool, message: str)
        """
        try:
            num_vectors = len(embeddings)

            # Choose index type based on dataset size and current threshold
            if num_vectors <= self.ivf_threshold:
                self.index = self._create_flat_ip_index()
                index_type = "Flat IP"
            else:
                self.index = self._create_ivf_index(num_vectors)
                index_type = "IVF"

            # Train index if needed (only for IVF)
            if hasattr(self.index, 'is_trained') and not self.index.is_trained:
                self.index.train(embeddings.astype('float32'))

            # Add embeddings to index
            self.index.add(embeddings.astype('float32'))
            self.labels = list(labels)

            message = f"Built {index_type} index with {num_vectors} vectors (threshold: {self.ivf_threshold})"
            return True, message

        except Exception as e:
            return False, f"Error building index: {e}"

    def search(self, query_embedding, top_k=5):
        """
        Search for similar faces.

        Args:
            query_embedding: numpy array of shape (embedding_dim,)
            top_k: number of top results to return

        Returns:
            tuple: (similarities, indices, labels) or (None, None, None)
        """
        if self.index is None or self.index.ntotal == 0:
            return None, None, None

        try:
            # Ensure query is 2D and normalized
            if query_embedding.ndim == 1:
                query_embedding = query_embedding.reshape(1, -1)

            # Normalize query embedding
            norm = np.linalg.norm(query_embedding)
            if norm > 0:
                query_embedding = query_embedding / norm

            # Search
            similarities, indices = self.index.search(
                query_embedding.astype('float32'), top_k
            )

            # Get corresponding labels
            result_labels = []
            for idx in indices[0]:
                if 0 <= idx < len(self.labels):
                    result_labels.append(self.labels[idx])
                else:
                    result_labels.append("Unknown")

            return similarities[0], indices[0], result_labels

        except Exception as e:
            print(f"Search error: {e}")
            return None, None, None

    def save_index(self):
        """Save index and labels to disk."""
        try:
            if self.index is not None:
                index_path = os.path.join(self.index_dir, f'{self.dataset_name}.index')
                labels_path = os.path.join(self.index_dir, f'{self.dataset_name}_labels.npy')
                config_path = os.path.join(self.index_dir, f'{self.dataset_name}_config.npy')

                faiss.write_index(self.index, index_path)
                np.save(labels_path, np.array(self.labels))
                np.save(config_path, {'ivf_threshold': self.ivf_threshold})

                return True, "Index saved successfully"
            return False, "No index to save"

        except Exception as e:
            return False, f"Error saving index: {e}"

    def load_index(self):
        """Load index and labels from disk."""
        try:
            index_path = os.path.join(self.index_dir, f'{self.dataset_name}.index')
            labels_path = os.path.join(self.index_dir, f'{self.dataset_name}_labels.npy')
            config_path = os.path.join(self.index_dir, f'{self.dataset_name}_config.npy')

            if os.path.exists(index_path) and os.path.exists(labels_path):
                self.index = faiss.read_index(index_path)
                self.labels = np.load(labels_path).tolist()

                # Load config if exists
                if os.path.exists(config_path):
                    config = np.load(config_path, allow_pickle=True).item()
                    self.ivf_threshold = config.get('ivf_threshold', 500)

                return True, "Index loaded successfully"

            return False, "Index files not found"

        except Exception as e:
            return False, f"Error loading index: {e}"

    def get_stats(self):
        """Get index statistics."""
        if self.index is not None:
            current_type = 'Flat IP' if self.index.ntotal <= self.ivf_threshold else 'IVF'
            return {
                'total_vectors': self.index.ntotal,
                'embedding_dim': self.embedding_dim,
                'unique_labels': len(set(self.labels)),
                'index_type': current_type,
                'ivf_threshold': self.ivf_threshold
            }

        return {
            'total_vectors': 0,
            'embedding_dim': self.embedding_dim,
            'unique_labels': 0,
            'index_type': 'None',
            'ivf_threshold': self.ivf_threshold
        }
