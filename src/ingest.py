"""
Visual Cortex - Video Ingestion & Embedding Engine
Extracts frames from video at 0.5fps and generates CLIP embeddings.

Why 0.5fps? Safety violations are sustained actions (worker without helmet for 10+ seconds),
not split-second events. This downsampling reduces compute by 60x while maintaining detection accuracy.
"""

import cv2
import torch
import base64
import numpy as np
from PIL import Image
from io import BytesIO
from typing import List, Tuple, Optional
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass


@dataclass
class VideoFrame:
    """Container for processed video frame data."""
    timestamp: float  # Seconds from video start
    frame_base64: str  # Base64-encoded JPEG
    embedding: np.ndarray  # 512-dim CLIP vector
    video_id: str  # Source identifier


class VideoProcessor:
    """
    Processes video files into searchable embeddings.
    
    Architecture:
    1. Extract frames at 0.5fps (cv2)
    2. Resize to 224x224 (CLIP input requirement)
    3. Batch encode to 512-dim vectors
    4. Store as base64 for retrieval
    """
    
    def __init__(self, model_name: str = "clip-ViT-B-32"):
        """
        Initialize the video processor with CLIP model.
        
        Args:
            model_name: SentenceTransformer model identifier
        """
        # Cross-platform device selection: CUDA > MPS > CPU
        if torch.cuda.is_available():
            self.device = "cuda"
            print("✓ Using CUDA (NVIDIA GPU) acceleration")
        elif torch.backends.mps.is_available():
            self.device = "mps"
            print("✓ Using MPS (Apple Silicon) acceleration")
        else:
            self.device = "cpu"
            print("⚠ No GPU detected, using CPU")
        
        # Load CLIP model for vision-language embeddings
        # Why CLIP? It's trained on 400M image-text pairs, enabling zero-shot classification
        self.model = SentenceTransformer(model_name, device=self.device)
        self.fps_target = 0.5  # Extract 1 frame every 2 seconds
        
    def _frame_to_base64(self, frame: np.ndarray) -> str:
        """
        Convert OpenCV frame to base64-encoded JPEG.
        
        Why base64? LanceDB stores strings natively. Alternative would be saving
        to disk and storing file paths, but that complicates deployment.
        """
        # Convert BGR (OpenCV) to RGB (PIL)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        
        # Encode as JPEG in memory
        buffered = BytesIO()
        pil_image.save(buffered, format="JPEG", quality=85)
        
        # Convert to base64 string
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return img_str
    
    def _base64_to_pil(self, base64_str: str) -> Image.Image:
        """Convert base64 string back to PIL Image."""
        img_data = base64.b64decode(base64_str)
        return Image.open(BytesIO(img_data))
    
    def extract_frames(
        self,
        video_path: str,
        video_id: Optional[str] = None,
        loop_offset: float = 0.0,
    ) -> List[VideoFrame]:
        """
        Extract and process frames from video file.
        
        Args:
            video_path: Path to video file (MP4, AVI, MOV)
            video_id: Optional identifier for source tracking
            
        Returns:
            List of VideoFrame objects with embeddings
            
        Raises:
            ValueError: If video cannot be opened
        """
        if video_id is None:
            video_id = video_path.split("/")[-1]  # Use filename as ID
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        
        print(f"📹 Video: {duration:.1f}s @ {fps:.1f}fps")
        print(f"🎯 Extracting {int(duration * self.fps_target)} frames @ {self.fps_target}fps")
        
        frames_data = []
        frame_images = []  # For batch embedding
        frame_interval = int(fps / self.fps_target)  # Extract every Nth frame
        
        frame_count = 0
        extracted_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract frame at target interval
            if frame_count % frame_interval == 0:
                timestamp = frame_count / fps + loop_offset
                
                # Resize to CLIP input size (224x224)
                # Why resize here? Reduces memory footprint before batching
                resized = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
                
                # Store for batch processing
                frame_images.append(resized)
                
                # Convert to base64 for storage
                base64_str = self._frame_to_base64(resized)
                
                frames_data.append({
                    "timestamp": timestamp,
                    "frame_base64": base64_str,
                    "video_id": video_id
                })
                
                extracted_count += 1
            
            frame_count += 1
        
        cap.release()
        
        print(f"✓ Extracted {extracted_count} frames")
        
        # Batch generate embeddings
        # Why batch? GPU/MPS utilization is much higher with batches vs. sequential
        print("🧠 Generating CLIP embeddings...")
        embeddings = self._generate_embeddings(frame_images)
        
        # Combine data with embeddings
        video_frames = []
        for frame_data, embedding in zip(frames_data, embeddings):
            video_frames.append(VideoFrame(
                timestamp=frame_data["timestamp"],
                frame_base64=frame_data["frame_base64"],
                embedding=embedding,
                video_id=frame_data["video_id"]
            ))
        
        print(f"✓ Generated {len(embeddings)} embeddings")
        return video_frames
    
    def _generate_embeddings(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        Generate CLIP embeddings for batch of frames.
        
        Args:
            frames: List of OpenCV frames (BGR, 224x224)
            
        Returns:
            NumPy array of shape (N, 512) with L2-normalized embeddings
        """
        # Convert OpenCV frames to PIL Images
        pil_images = []
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_images.append(Image.fromarray(rgb))
        
        # Generate embeddings in batches
        # Why batch? CLIP's CNN is optimized for batch processing (GPU parallelization)
        batch_size = 8  # Conservative batch for edge hardware; increase on server GPUs
        all_embeddings = []
        
        for i in range(0, len(pil_images), batch_size):
            batch = pil_images[i:i + batch_size]
            
            # ⚠️ CRITICAL: normalize_embeddings=True forces L2 norm = 1.0
            # This converts raw embeddings to unit vectors, making L2 distance
            # equivalent to cosine similarity for ranking purposes.
            # Without this, distances are unbounded and thresholds are meaningless!
            batch_embeddings = self.model.encode(
                batch,
                normalize_embeddings=True,  # REQUIRED for cosine similarity!
                show_progress_bar=False,
                device=self.device
            )
            all_embeddings.append(batch_embeddings)
        
        # Combine all batches
        embeddings = np.vstack(all_embeddings)
        
        print(f"✓ Generated {len(embeddings)} embeddings (shape: {embeddings.shape})")
        
        # Verify normalization (L2 norm should be ~1.0 for all vectors)
        norms = np.linalg.norm(embeddings, axis=1)
        print(f"✓ Vector norms: min={norms.min():.3f}, max={norms.max():.3f}, mean={norms.mean():.3f}")
        if not np.allclose(norms, 1.0, atol=0.01):
            print("⚠️ WARNING: Embeddings not properly normalized!")
        
        return embeddings
    
    def encode_text_query(self, query: str) -> np.ndarray:
        """
        Encode text query to CLIP embedding space.
        
        Args:
            query: Natural language safety rule (e.g., "worker not wearing helmet")
            
        Returns:
            512-dim embedding vector
        """
        # CLIP's magic: text and images share the same embedding space
        # This enables zero-shot detection via cosine similarity
        embedding = self.model.encode(query, convert_to_numpy=True)
        return embedding


if __name__ == "__main__":
    # Quick test
    processor = VideoProcessor()
    print("VideoProcessor initialized successfully!")
    
    # Test text encoding
    query_embedding = processor.encode_text_query("person without safety helmet")
    print(f"Query embedding shape: {query_embedding.shape}")
