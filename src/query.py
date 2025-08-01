import os  # Thêm dòng này
from PIL import Image
from .data_preparation import DataPreparation
from .indexing import FaceIndexing


class FaceQuery:
    """Unified query module for face recognition system."""

    def __init__(self, dataset_name='attendance', similarity_threshold=0.7, ivf_threshold=500):
        """
        Initialize face query system.

        Args:
            dataset_name: Name of dataset
            similarity_threshold: Minimum similarity for valid matches
            ivf_threshold: Threshold for IVF indexing
        """
        self.dataset_name = dataset_name
        self.similarity_threshold = similarity_threshold

        # Initialize components with IVF threshold
        self.data_prep = DataPreparation(dataset_name=dataset_name)
        self.indexing = FaceIndexing(dataset_name=dataset_name, ivf_threshold=ivf_threshold)

        # Try to load existing index
        self.indexing.load_index()

    def build_system(self):
        """Build complete system from raw images."""
        try:
            # Step 1: Build embeddings from images
            success, message = self.data_prep.build_dataset()
            if not success:
                return False, message

            # Step 2: Load embeddings and build index
            embeddings, labels = self.data_prep.load_dataset()
            if embeddings is None:
                return False, "No embeddings found"

            success, message = self.indexing.build_index(embeddings, labels)
            if not success:
                return False, message

            # Step 3: Save index
            success, save_message = self.indexing.save_index()

            return True, f"{message}. {save_message}"

        except Exception as e:
            return False, f"Error building system: {e}"

    def search_face(self, image_path_or_pil, top_k=5):
        """
        Search for similar faces with face cropping for display.

        Args:
            image_path_or_pil: Path to image file or PIL Image
            top_k: Number of top results

        Returns:
            dict: Search results with status, message, results, and face images
        """
        try:
            # Load and preprocess query image
            if isinstance(image_path_or_pil, str):
                image = Image.open(image_path_or_pil)
            else:
                image = image_path_or_pil

            # Extract embedding
            image_tensor = self.data_prep._preprocess_image(image)
            query_embedding = self.data_prep._extract_embedding(image_tensor)

            # Get cropped face for display
            query_face = self.data_prep.detect_and_crop_face(image)

            # Search in index
            similarities, indices, labels = self.indexing.search(query_embedding, top_k)

            if similarities is None:
                return {
                    'status': 'error',
                    'message': 'Search failed or no index available',
                    'results': [],
                    'query_face': query_face
                }

            # Filter by threshold and format results with face images
            results = []
            for sim, idx, label in zip(similarities, indices, labels):
                if sim >= self.similarity_threshold:
                    similarity_percentage = float(sim) * 100

                    # Get face image for result
                    result_face = self._get_person_face(label)

                    results.append({
                        'name': label,
                        'similarity': float(sim),
                        'similarity_percentage': similarity_percentage,
                        'confidence': self._get_confidence_level(similarity_percentage),
                        'face_image': result_face
                    })

            if results:
                return {
                    'status': 'success',
                    'message': f'Found {len(results)} matches',
                    'results': results,
                    'query_face': query_face
                }
            else:
                return {
                    'status': 'no_matches',
                    'message': 'No faces found above similarity threshold',
                    'results': [],
                    'query_face': query_face
                }

        except Exception as e:
            return {
                'status': 'error',
                'message': f'Search error: {e}',
                'results': [],
                'query_face': None
            }

    def _get_person_face(self, person_name):
        """Get cropped face image for a person."""
        try:
            # Look for person's image in raw_images
            for ext in ['jpg', 'jpeg', 'png']:
                image_path = f"data/raw_images/{person_name}.{ext}"
                if os.path.exists(image_path):
                    image = Image.open(image_path)
                    return self.data_prep.detect_and_crop_face(image)

            # Return None if image not found
            return None

        except Exception as e:
            print(f"Error getting face for {person_name}: {e}")
            return None

    def add_person(self, image_path, person_name=None):
        """Add new person to system with better image handling."""
        try:
            # Copy image to raw_images directory first
            import shutil
            import os

            if person_name:
                # Use custom name
                filename = f"{person_name}.jpg"
            else:
                # Use original filename
                filename = os.path.basename(image_path)

            dest_path = os.path.join("data/raw_images", filename)

            # Ensure image is in RGB format before saving
            image = Image.open(image_path)
            if image.mode != 'RGB':
                image = image.convert('RGB')

            image.save(dest_path, 'JPEG', quality=95)

            # Add to data preparation using saved path
            success, message = self.data_prep.add_image(dest_path)
            if not success:
                return False, message

            # Rebuild index with new data
            embeddings, labels = self.data_prep.load_dataset()
            success, index_message = self.indexing.build_index(embeddings, labels)
            if not success:
                return False, f"Failed to rebuild index: {index_message}"

            # Save updated index
            self.indexing.save_index()

            return True, f"Successfully added person. {message}"

        except Exception as e:
            return False, f"Error adding person: {e}"

    def delete_person(self, person_name):
        """Delete person from system."""
        try:
            # Delete from data preparation
            success, message = self.data_prep.delete_image(person_name)
            if not success:
                return False, message

            # Also delete physical file
            import os
            for ext in ['jpg', 'jpeg', 'png']:
                file_path = f"data/raw_images/{person_name}.{ext}"
                if os.path.exists(file_path):
                    os.remove(file_path)
                    break

            # Rebuild index
            embeddings, labels = self.data_prep.load_dataset()
            if embeddings is not None:
                success, index_message = self.indexing.build_index(embeddings, labels)
                if success:
                    self.indexing.save_index()

            return True, f"Successfully deleted person. {message}"

        except Exception as e:
            return False, f"Error deleting person: {e}"

    def rename_person(self, old_name, new_name):
        """Rename person in system."""
        try:
            # Rename in dataset
            success, message = self.data_prep.rename_person(old_name, new_name)
            if not success:
                return False, message

            # Rename physical file
            import os
            for ext in ['jpg', 'jpeg', 'png']:
                old_path = f"data/raw_images/{old_name}.{ext}"
                if os.path.exists(old_path):
                    new_path = f"data/raw_images/{new_name}.{ext}"
                    os.rename(old_path, new_path)
                    break

            # Rebuild index with updated labels
            embeddings, labels = self.data_prep.load_dataset()
            success, index_message = self.indexing.build_index(embeddings, labels)
            if success:
                self.indexing.save_index()

            return True, f"Successfully renamed person. {message}"

        except Exception as e:
            return False, f"Error renaming person: {e}"

    def get_system_stats(self):
        """Get system statistics."""
        data_info = self.data_prep.get_dataset_info()
        index_stats = self.indexing.get_stats()

        return {
            'total_people': data_info['unique_people'],
            'total_images': data_info['total_images'],
            'people_list': data_info['people_list'],
            'index_type': index_stats['index_type'],
            'ivf_threshold': index_stats['ivf_threshold'],
            'system_ready': index_stats['total_vectors'] > 0
        }

    def _get_confidence_level(self, similarity_percentage):
        """Get confidence level based on similarity percentage."""
        if similarity_percentage >= 85:
            return 'High'
        elif similarity_percentage >= 75:
            return 'Medium'
        else:
            return 'Low'

    def update_threshold(self, new_threshold):
        """Update similarity threshold."""
        self.similarity_threshold = max(0.0, min(1.0, new_threshold))
        return self.similarity_threshold

    def update_ivf_threshold(self, new_ivf_threshold):
        """Update IVF threshold and rebuild index if needed."""
        try:
            old_threshold = self.indexing.ivf_threshold
            self.indexing.update_ivf_threshold(new_ivf_threshold)

            # If threshold changed and we have data, rebuild index
            if old_threshold != self.indexing.ivf_threshold:
                embeddings, labels = self.data_prep.load_dataset()
                if embeddings is not None:
                    success, message = self.indexing.build_index(embeddings, labels)
                    if success:
                        self.indexing.save_index()
                        return True, f"IVF threshold updated to {self.indexing.ivf_threshold}. {message}"

            return True, f"IVF threshold set to {self.indexing.ivf_threshold}"

        except Exception as e:
            return False, f"Error updating IVF threshold: {e}"
