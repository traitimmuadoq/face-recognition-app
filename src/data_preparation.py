import os
import glob
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN


class DataPreparation:
    """Simplified data preparation module for face recognition."""

    def __init__(self, image_dir='data/raw_images',
                 embedding_dir='data/embeddings',
                 dataset_name='attendance'):
        """
        Initialize data preparation module.

        Args:
            image_dir: Directory containing raw images
            embedding_dir: Directory to save embeddings
            dataset_name: Name of dataset
        """
        self.image_dir = image_dir
        self.embedding_dir = embedding_dir
        self.dataset_name = dataset_name
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Load InceptionResnetV1 model with vggface2 pretrained weights
        self.model = InceptionResnetV1(pretrained='vggface2').to(self.device).eval()
        self.detector = MTCNN(image_size=160, margin=0, keep_all=False,
                             device=self.device)

        # Create directories if not exist
        os.makedirs(self.embedding_dir, exist_ok=True)

    def _load_image_paths(self):
        """Load all image paths from image directory."""
        extensions = ['*.jpg', '*.jpeg', '*.png']
        image_paths = []

        for ext in extensions:
            pattern = os.path.join(self.image_dir, ext)
            image_paths.extend(glob.glob(pattern))

        return image_paths

    def _preprocess_image(self, image):
        """
        Preprocess PIL image for model input.

        Args:
            image: PIL Image

        Returns:
            torch.Tensor: Preprocessed image tensor
        """
        # Ensure RGB format (fix RGBA issue)
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Try face detection first
        face_tensor = self.detector(image)

        if face_tensor is not None:
            return face_tensor.unsqueeze(0).to(self.device)
        else:
            # Fallback: manual resize if no face detected
            image = image.resize((160, 160))
            img_array = np.array(image).astype(np.float32) / 255.0

            # Convert to tensor: (H,W,C) -> (C,H,W) -> (1,C,H,W)
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
            img_tensor = img_tensor.unsqueeze(0).to(self.device)

            return img_tensor

    def detect_and_crop_face(self, image):
        """
        Detect and crop face from PIL image for display.

        Args:
            image: PIL Image

        Returns:
            PIL.Image: Cropped face image in RGB format, or resized original if no face detected
        """
        # Ensure RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Try face detection
        face_tensor = self.detector(image)

        if face_tensor is not None:
            # Convert tensor back to PIL Image
            # face_tensor is already normalized, need to denormalize
            face_array = face_tensor.cpu().numpy()
            face_array = (face_array * 127.5 + 127.5).astype(np.uint8)  # Denormalize
            face_array = np.transpose(face_array, (1, 2, 0))  # CHW to HWC
            face_image = Image.fromarray(face_array, 'RGB')
            return face_image
        else:
            # Return resized original image if no face detected
            return image.resize((160, 160))

    def _extract_embedding(self, image_tensor):
        """
        Extract normalized embedding from image tensor.

        Args:
            image_tensor: Preprocessed image tensor

        Returns:
            np.ndarray: Normalized 512-dim embedding
        """
        with torch.no_grad():
            embedding = self.model(image_tensor)

        # Convert to numpy and normalize for cosine similarity
        embedding = embedding.squeeze(0).cpu().numpy()
        embedding = embedding / np.linalg.norm(embedding)

        return embedding

    def build_dataset(self):
        """
        Build dataset by processing all images in image_dir.

        Returns:
            tuple: (success: bool, message: str)
        """
        image_paths = self._load_image_paths()

        if not image_paths:
            return False, 'No images found in image directory.'

        embeddings = []
        labels = []

        print(f"Processing {len(image_paths)} images...")

        for i, img_path in enumerate(image_paths):
            try:
                # Load and preprocess image
                image = Image.open(img_path)
                image_tensor = self._preprocess_image(image)

                # Extract embedding
                embedding = self._extract_embedding(image_tensor)

                # Get label from filename
                label = os.path.splitext(os.path.basename(img_path))[0]

                embeddings.append(embedding)
                labels.append(label)

                print(f"Processed {i+1}/{len(image_paths)}: {label}")

            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue

        if not embeddings:
            return False, 'No valid embeddings extracted.'

        # Save embeddings and labels
        embeddings = np.vstack(embeddings)
        labels = np.array(labels)

        embedding_path = os.path.join(self.embedding_dir,
                                    f'{self.dataset_name}_embeddings.npy')
        label_path = os.path.join(self.embedding_dir,
                                f'{self.dataset_name}_labels.npy')

        np.save(embedding_path, embeddings)
        np.save(label_path, labels)

        return True, f'Dataset built successfully with {len(labels)} images.'

    def add_image(self, image_path):
        """
        Add single image to existing dataset.

        Args:
            image_path: Path to new image

        Returns:
            tuple: (success: bool, message: str)
        """
        try:
            # Process new image
            image = Image.open(image_path)
            image_tensor = self._preprocess_image(image)
            new_embedding = self._extract_embedding(image_tensor)
            new_label = os.path.splitext(os.path.basename(image_path))[0]

            # Load existing data
            embeddings, labels = self.load_dataset()

            if embeddings is not None:
                # Append to existing data
                embeddings = np.vstack([embeddings, new_embedding])
                labels = np.append(labels, new_label)
            else:
                # Create new dataset
                embeddings = np.array([new_embedding])
                labels = np.array([new_label])

            # Save updated dataset
            embedding_path = os.path.join(self.embedding_dir,
                                        f'{self.dataset_name}_embeddings.npy')
            label_path = os.path.join(self.embedding_dir,
                                    f'{self.dataset_name}_labels.npy')

            np.save(embedding_path, embeddings)
            np.save(label_path, labels)

            return True, f'Successfully added {new_label}.'

        except Exception as e:
            return False, f'Error adding image: {e}'

    def delete_image(self, label_to_remove):
        """
        Delete image from dataset by label.

        Args:
            label_to_remove: Label of image to remove

        Returns:
            tuple: (success: bool, message: str)
        """
        embeddings, labels = self.load_dataset()

        if embeddings is None:
            return False, 'No dataset found.'

        # Find indices to keep
        keep_mask = labels != label_to_remove

        if keep_mask.sum() == len(labels):
            return False, f'Label "{label_to_remove}" not found.'

        # Filter data
        embeddings = embeddings[keep_mask]
        labels = labels[keep_mask]

        # Save updated dataset
        embedding_path = os.path.join(self.embedding_dir,
                                    f'{self.dataset_name}_embeddings.npy')
        label_path = os.path.join(self.embedding_dir,
                                f'{self.dataset_name}_labels.npy')

        np.save(embedding_path, embeddings)
        np.save(label_path, labels)

        return True, f'Successfully deleted "{label_to_remove}".'

    def rename_person(self, old_label, new_label):
        """
        Rename person in dataset.

        Args:
            old_label: Current label
            new_label: New label

        Returns:
            tuple: (success: bool, message: str)
        """
        embeddings, labels = self.load_dataset()

        if embeddings is None:
            return False, 'No dataset found.'

        # Check if old label exists
        if old_label not in labels:
            return False, f'Label "{old_label}" not found.'

        # Check if new label already exists
        if new_label in labels:
            return False, f'Label "{new_label}" already exists.'

        # Update labels
        labels[labels == old_label] = new_label

        # Save updated dataset
        label_path = os.path.join(self.embedding_dir,
                                f'{self.dataset_name}_labels.npy')
        np.save(label_path, labels)

        return True, f'Successfully renamed "{old_label}" to "{new_label}".'

    def load_dataset(self):
        """
        Load embeddings and labels from files.

        Returns:
            tuple: (embeddings: np.ndarray, labels: np.ndarray) or (None, None)
        """
        embedding_path = os.path.join(self.embedding_dir,
                                    f'{self.dataset_name}_embeddings.npy')
        label_path = os.path.join(self.embedding_dir,
                                f'{self.dataset_name}_labels.npy')

        if os.path.exists(embedding_path) and os.path.exists(label_path):
            embeddings = np.load(embedding_path)
            labels = np.load(label_path)
            return embeddings, labels

        return None, None

    def get_dataset_info(self):
        """
        Get information about current dataset.

        Returns:
            dict: Dataset information
        """
        embeddings, labels = self.load_dataset()

        if embeddings is not None:
            unique_people = len(np.unique(labels))
            total_images = len(labels)

            return {
                'total_images': total_images,
                'unique_people': unique_people,
                'embedding_dim': embeddings.shape[1],
                'people_list': sorted(list(np.unique(labels)))
            }

        return {
            'total_images': 0,
            'unique_people': 0,
            'embedding_dim': 0,
            'people_list': []
        }
