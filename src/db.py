"""
Memory - Vector Database Layer
Handles storage and retrieval of frame embeddings using LanceDB.

Why LanceDB?
- Embedded (no server required)
- Multi-modal native (vectors + images + metadata)
- Fast IVF-PQ indexing for sub-50ms search on 10+ hours of footage
- Disk-based (unlike FAISS which is in-memory)
"""

import lancedb
import pyarrow as pa
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path


class VectorMemory:
    """
    Manages frame embeddings and retrieval using LanceDB.
    
    Schema:
    - vector: Float32[512] - CLIP embeddings
    - timestamp: Float - seconds from video start
    - frame_base64: String - base64-encoded JPEG
    - video_id: String - source video identifier
    """
    
    def __init__(self, db_path: str = "./data/lancedb"):
        """
        Initialize LanceDB connection.
        
        Args:
            db_path: Path to LanceDB storage directory
        """
        # Create data directory if it doesn't exist
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Connect to LanceDB
        # Why local? Edge deployment doesn't need cloud infrastructure
        self.db = lancedb.connect(db_path)
        self.table_name = "video_frames"
        self.table = None
        
        # Define schema
        # Using PyArrow for type safety and performance
        self.schema = pa.schema([
            pa.field("vector", pa.list_(pa.float32(), 512)),  # Fixed-size list
            pa.field("timestamp", pa.float32()),
            pa.field("frame_base64", pa.string()),
            pa.field("video_id", pa.string()),
        ])
        
        print(f"✓ Connected to LanceDB at {db_path}")
    
    def insert_frames(self, frames: List[Any]) -> None:
        """
        Insert video frames into the database.
        
        Args:
            frames: List of VideoFrame objects from VideoProcessor
            
        Note: Creates table on first insert, appends on subsequent calls
        """
        if len(frames) == 0:
            print("⚠ No frames to insert")
            return
        
        # Convert VideoFrame objects to dict format
        data = []
        for frame in frames:
            data.append({
                "vector": frame.embedding.tolist(),  # Convert numpy to list
                "timestamp": float(frame.timestamp),
                "frame_base64": frame.frame_base64,
                "video_id": frame.video_id
            })
        
        # Create or append to table
        if self.table_name not in self.db.table_names():
            # First insert - create table
            self.table = self.db.create_table(
                self.table_name,
                data=data,
                schema=self.schema
            )
            print(f"✓ Created table '{self.table_name}' with {len(data)} frames")
            
            # Create IVF-PQ index for fast ANN search
            # Why IVF-PQ? Reduces search from O(N) to O(sqrt(N)) with minimal accuracy loss
            # IVF: Inverted File Index (clusters vectors)
            # PQ: Product Quantization (compresses vectors)
            self._create_index()
        else:
            # Append to existing table
            self.table = self.db.open_table(self.table_name)
            self.table.add(data)
            print(f"✓ Added {len(data)} frames to existing table")
    
    def _create_index(self) -> None:
        """
        Create IVF-PQ index for fast approximate nearest neighbor search.
        
        Index Parameters:
        - num_partitions: Number of IVF clusters (sqrt(N) is a good heuristic)
        - num_sub_vectors: PQ splits vectors into sub-vectors (512/8 = 64 dims each)
        
        Performance: Reduces 10,000-frame search from ~500ms to <50ms
        """
        if self.table is None:
            return
        
        # Get table size to determine optimal partitions
        table_size = len(self.table)
        
        # Only create index if table is large enough
        # IVF-PQ requires at least 256 vectors (LanceDB minimum)
        if table_size < 256:
            print(f"⚠ Table too small ({table_size} rows) for IVF-PQ index, using brute-force search")
            return
        
        num_partitions = max(int(np.sqrt(table_size)), 16)
        
        try:
            self.table.create_index(
                metric="cosine",  # CLIP embeddings are L2-normalized, cosine is appropriate
                num_partitions=num_partitions,
                num_sub_vectors=8,  # 512 / 8 = 64 dims per sub-vector
                index_cache_size=256  # MB of cache for index
            )
            print(f"✓ Created IVF-PQ index with {num_partitions} partitions")
        except Exception as e:
            print(f"⚠ Index creation skipped: {e}")
    
    def search_similar(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 5,
        video_id: Optional[str] = None
    ) -> List[Dict]:
        """
        Search for frames semantically similar to query embedding.
        
        Args:
            query_embedding: Query vector (512-dim from CLIP)
            top_k: Number of results to return
            video_id: Optional filter by specific video
            
        Returns:
            List of dicts with frame_base64, timestamp, video_id, and NORMALIZED score (0-1)
        """
        if self.table is None:
            if self.table_name in self.db.table_names():
                self.table = self.db.open_table(self.table_name)
            else:
                print("⚠ No data in database")
                return []
        
        # Convert numpy array to list for LanceDB
        query_vector = query_embedding.tolist()
        
        # Build search query with cosine metric
        search = self.table.search(query_vector).limit(top_k).metric("cosine")
        
        # Apply filter if video_id specified
        if video_id is not None:
            search = search.where(f"video_id = '{video_id}'")
        
        # Execute search
        results = search.to_list()
        
        # Format results with NORMALIZED scores
        # LanceDB cosine distance is in range [0, 2]
        # Convert to similarity: similarity = 1 - (distance / 2)
        formatted_results = []
        for result in results:
            distance = result.get("_distance", 0)
            # Normalize cosine distance [0,2] to similarity [0,1]
            similarity = max(0.0, min(1.0, 1.0 - (distance / 2.0)))
            
            formatted_results.append({
                "timestamp": result["timestamp"],
                "frame_base64": result["frame_base64"],
                "video_id": result["video_id"],
                "score": similarity,  # Now properly normalized!
                "_vector": result.get("vector", None)  # Include for contrastive scoring
            })
        
        print(f"✓ Found {len(formatted_results)} similar frames")
        return formatted_results
    
    def clear_table(self) -> None:
        """Delete all data (useful for testing/demos)."""
        if self.table_name in self.db.table_names():
            self.db.drop_table(self.table_name)
            self.table = None
            print(f"✓ Cleared table '{self.table_name}'")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        if self.table is None:
            if self.table_name in self.db.table_names():
                self.table = self.db.open_table(self.table_name)
            else:
                return {"total_frames": 0, "videos": []}
        
        total = len(self.table)
        
        # Get unique video IDs
        # Note: This is a simple scan, optimize if dataset is very large
        videos = set()
        for row in self.table.to_pandas()["video_id"]:
            videos.add(row)
        
        return {
            "total_frames": total,
            "videos": list(videos),
            "num_videos": len(videos)
        }


if __name__ == "__main__":
    # Quick test
    db = VectorMemory()
    stats = db.get_stats()
    print(f"Database stats: {stats}")
