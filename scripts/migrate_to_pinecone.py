"""
One-time migration script to upload existing embeddings to Pinecone.

This script:
1. Loads pre-computed embeddings from numpy files
2. Loads song metadata from CSV
3. Matches track IDs between embeddings and metadata
4. Upserts all vectors to Pinecone in batches

The script is idempotent - it can be safely re-run without duplicating data.
Pinecone will overwrite existing vectors with the same ID.

Usage:
    python scripts/migrate_to_pinecone.py --embeddings-path <path> --track-ids-path <path> --metadata-path <path>
    
    Or with environment variables:
    EMBEDDINGS_PATH=<path> TRACK_IDS_PATH=<path> METADATA_PATH=<path> python scripts/migrate_to_pinecone.py
"""
import argparse
import asyncio
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_settings
from app.services.vector_store import PineconeService
from app.utils.logger import get_logger, setup_logging

# Initialize logging
setup_logging()
logger = get_logger(__name__)


def load_embeddings(embeddings_path: str) -> np.ndarray:
    """
    Load embeddings from numpy file.
    
    Args:
        embeddings_path: Path to the .npy file containing embeddings
        
    Returns:
        NumPy array of embeddings
    """
    logger.info("Loading embeddings", path=embeddings_path)
    
    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    
    embeddings = np.load(embeddings_path)
    logger.info(
        "Embeddings loaded",
        shape=embeddings.shape,
        dtype=str(embeddings.dtype),
    )
    
    return embeddings


def load_track_ids(track_ids_path: str) -> np.ndarray:
    """
    Load track IDs from numpy file.
    
    Args:
        track_ids_path: Path to the .npy file containing track IDs
        
    Returns:
        NumPy array of track IDs
    """
    logger.info("Loading track IDs", path=track_ids_path)
    
    if not os.path.exists(track_ids_path):
        raise FileNotFoundError(f"Track IDs file not found: {track_ids_path}")
    
    track_ids = np.load(track_ids_path, allow_pickle=True)
    logger.info("Track IDs loaded", count=len(track_ids))
    
    return track_ids


def load_metadata(metadata_path: str) -> pd.DataFrame:
    """
    Load song metadata from CSV file.
    
    Args:
        metadata_path: Path to the CSV file containing metadata
        
    Returns:
        DataFrame with song metadata
    """
    logger.info("Loading metadata", path=metadata_path)
    
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    
    df = pd.read_csv(metadata_path)
    logger.info(
        "Metadata loaded",
        rows=len(df),
        columns=list(df.columns),
    )
    
    return df


def create_metadata_lookup(df: pd.DataFrame) -> dict:
    """
    Create a lookup dictionary from track_id to metadata.
    
    Args:
        df: DataFrame with song metadata
        
    Returns:
        Dictionary mapping track_id to metadata dict
    """
    lookup = {}
    
    for _, row in df.iterrows():
        track_id = row.get("track_id", "")
        if not track_id:
            continue
        
        metadata = {
            "track_id": str(track_id),
            "title": str(row.get("name", "Unknown")),
            "artist": str(row.get("artist", "Unknown")),
        }
        
        # Add optional fields if present
        if "spotify_id" in row and pd.notna(row["spotify_id"]):
            metadata["spotify_id"] = str(row["spotify_id"])
        
        if "album" in row and pd.notna(row["album"]):
            metadata["album"] = str(row["album"])
        
        lookup[track_id] = metadata
    
    logger.info("Metadata lookup created", entries=len(lookup))
    return lookup


async def migrate_to_pinecone(
    embeddings: np.ndarray,
    track_ids: np.ndarray,
    metadata_lookup: dict,
    batch_size: int = 100,
    namespace: str = "",
) -> dict:
    """
    Migrate embeddings to Pinecone.
    
    Args:
        embeddings: NumPy array of embeddings
        track_ids: NumPy array of track IDs
        metadata_lookup: Dictionary mapping track_id to metadata
        batch_size: Number of vectors per upsert batch
        namespace: Pinecone namespace
        
    Returns:
        Dictionary with migration statistics
    """
    pinecone_service = PineconeService()
    await pinecone_service.initialize()
    
    stats = {
        "total_embeddings": len(embeddings),
        "matched": 0,
        "unmatched": 0,
        "upserted": 0,
        "errors": 0,
    }
    
    # Prepare vectors for upsert
    vectors_to_upsert = []
    
    for i, (embedding, track_id) in enumerate(zip(embeddings, track_ids)):
        track_id_str = str(track_id)
        
        # Get metadata from lookup
        metadata = metadata_lookup.get(track_id_str)
        
        if metadata is None:
            stats["unmatched"] += 1
            # Create minimal metadata for unmatched tracks
            metadata = {
                "track_id": track_id_str,
                "title": "Unknown",
                "artist": "Unknown",
            }
        else:
            stats["matched"] += 1
        
        vectors_to_upsert.append({
            "id": track_id_str,
            "values": embedding.tolist(),
            "metadata": metadata,
        })
    
    logger.info(
        "Prepared vectors for upsert",
        matched=stats["matched"],
        unmatched=stats["unmatched"],
    )
    
    # Upsert in batches with progress bar
    total_batches = (len(vectors_to_upsert) + batch_size - 1) // batch_size
    
    with tqdm(total=len(vectors_to_upsert), desc="Upserting vectors") as pbar:
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            
            try:
                upserted = await pinecone_service.upsert_vectors(batch, namespace)
                stats["upserted"] += upserted
                pbar.update(len(batch))
            except Exception as e:
                logger.error(
                    "Batch upsert failed",
                    batch_start=i,
                    error=str(e),
                )
                stats["errors"] += 1
    
    # Get final index stats
    try:
        index_stats = await pinecone_service.get_index_stats()
        stats["final_vector_count"] = index_stats.get("total_vector_count", 0)
    except Exception as e:
        logger.warning("Could not get final index stats", error=str(e))
    
    await pinecone_service.close()
    
    return stats


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Migrate embeddings to Pinecone vector store"
    )
    
    parser.add_argument(
        "--embeddings-path",
        type=str,
        default=os.environ.get("EMBEDDINGS_PATH"),
        help="Path to embeddings numpy file",
    )
    
    parser.add_argument(
        "--track-ids-path",
        type=str,
        default=os.environ.get("TRACK_IDS_PATH"),
        help="Path to track IDs numpy file",
    )
    
    parser.add_argument(
        "--metadata-path",
        type=str,
        default=os.environ.get("METADATA_PATH"),
        help="Path to metadata CSV file",
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for upserts (default: 100)",
    )
    
    parser.add_argument(
        "--namespace",
        type=str,
        default="",
        help="Pinecone namespace (default: empty/default)",
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data without upserting to Pinecone",
    )
    
    return parser.parse_args()


async def main():
    """Main migration function."""
    args = parse_args()
    
    # Validate required paths
    if not args.embeddings_path:
        logger.error("Embeddings path not provided. Use --embeddings-path or set EMBEDDINGS_PATH")
        sys.exit(1)
    
    if not args.track_ids_path:
        logger.error("Track IDs path not provided. Use --track-ids-path or set TRACK_IDS_PATH")
        sys.exit(1)
    
    if not args.metadata_path:
        logger.error("Metadata path not provided. Use --metadata-path or set METADATA_PATH")
        sys.exit(1)
    
    logger.info("Starting Pinecone migration")
    logger.info(f"Embeddings: {args.embeddings_path}")
    logger.info(f"Track IDs: {args.track_ids_path}")
    logger.info(f"Metadata: {args.metadata_path}")
    
    try:
        # Load data
        embeddings = load_embeddings(args.embeddings_path)
        track_ids = load_track_ids(args.track_ids_path)
        metadata_df = load_metadata(args.metadata_path)
        
        # Validate dimensions
        if embeddings.shape[1] != 768:
            logger.warning(
                "Unexpected embedding dimension",
                expected=768,
                actual=embeddings.shape[1],
            )
        
        if len(embeddings) != len(track_ids):
            logger.error(
                "Mismatch between embeddings and track IDs",
                embeddings_count=len(embeddings),
                track_ids_count=len(track_ids),
            )
            sys.exit(1)
        
        # Create metadata lookup
        metadata_lookup = create_metadata_lookup(metadata_df)
        
        if args.dry_run:
            logger.info("Dry run mode - skipping actual upsert")
            
            # Count matches
            matched = sum(1 for tid in track_ids if str(tid) in metadata_lookup)
            
            logger.info(
                "Dry run complete",
                total_embeddings=len(embeddings),
                metadata_entries=len(metadata_lookup),
                matched=matched,
                unmatched=len(embeddings) - matched,
            )
            return
        
        # Perform migration
        stats = await migrate_to_pinecone(
            embeddings=embeddings,
            track_ids=track_ids,
            metadata_lookup=metadata_lookup,
            batch_size=args.batch_size,
            namespace=args.namespace,
        )
        
        # Log final statistics
        logger.info("Migration complete", **stats)
        
        print("\n" + "=" * 50)
        print("Migration Summary")
        print("=" * 50)
        print(f"Total embeddings:    {stats['total_embeddings']}")
        print(f"Matched metadata:    {stats['matched']}")
        print(f"Unmatched metadata:  {stats['unmatched']}")
        print(f"Vectors upserted:    {stats['upserted']}")
        print(f"Errors:              {stats['errors']}")
        if "final_vector_count" in stats:
            print(f"Final vector count:  {stats['final_vector_count']}")
        print("=" * 50)
        
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except Exception as e:
        logger.error("Migration failed", error=str(e))
        raise


if __name__ == "__main__":
    asyncio.run(main())
