"""
Waveform Generation Utility for Backend
Generates waveform data from audio files to be sent with stem separation results
"""

import numpy as np
import librosa
from typing import List, Dict
import json


class WaveformGenerator:
    """
    Generates waveform visualization data from audio files.
    This should be called on the backend after stem separation is complete.
    """

    def __init__(self, sample_size: int = 100):
        """
        Initialize the waveform generator.

        Args:
            sample_size: Number of waveform samples to generate (default: 100)
        """
        self.sample_size = sample_size

    def generate_waveform(self, audio_path: str) -> List[float]:
        """
        Generate waveform data from an audio file.

        Args:
            audio_path: Path to the audio file

        Returns:
            List of amplitude values (0.0 to 1.0) normalized
        """
        try:
            # Load audio file
            y, sr = librosa.load(audio_path, sr=None, mono=True)

            # Calculate block size for downsampling
            block_size = len(y) // self.sample_size

            waveform_data = []

            # Extract peak amplitude for each block
            for i in range(self.sample_size):
                start_idx = i * block_size
                end_idx = start_idx + block_size

                # Get the block of samples
                if end_idx <= len(y):
                    block = y[start_idx:end_idx]
                else:
                    block = y[start_idx:]

                # Get the maximum absolute amplitude in this block
                if len(block) > 0:
                    max_amplitude = float(np.max(np.abs(block)))
                else:
                    max_amplitude = 0.0

                # Ensure minimum visibility (0.1) and store
                waveform_data.append(max(0.1, min(1.0, max_amplitude)))

            return waveform_data

        except Exception as e:
            print(f"Error generating waveform for {audio_path}: {e}")
            # Return fallback flat waveform
            return [0.5] * self.sample_size

    def generate_waveforms_for_stems(
        self, stem_files: Dict[str, str]
    ) -> Dict[str, List[float]]:
        """
        Generate waveforms for all stem files.

        Args:
            stem_files: Dictionary mapping stem type to file path
                       e.g., {'drums': '/path/to/drums.mp3', ...}

        Returns:
            Dictionary mapping stem type to waveform data
        """
        waveforms = {}

        for stem_type, file_path in stem_files.items():
            waveforms[stem_type] = self.generate_waveform(file_path)

        return waveforms


# Example usage in your stem separation endpoint
def example_usage():
    """
    Example of how to integrate waveform generation into your API
    """
    # After stem separation is complete and files are saved
    stem_files = {
        'drums': '/path/to/output/drums.mp3',
        'bass': '/path/to/output/bass.mp3',
        'vocals': '/path/to/output/vocals.mp3',
        'other': '/path/to/output/other.mp3',
    }

    # Generate waveforms
    generator = WaveformGenerator(sample_size=100)
    waveforms = generator.generate_waveforms_for_stems(stem_files)

    # Include in your API response
    response = {
        'job_id': 'some-job-id',
        'status': 'completed',
        'stems': [
            {
                'type': 'drums',
                'format': 'mp3',
                'size_bytes': 1234567,
                'duration_seconds': 180,
                'waveform': waveforms['drums']  # Add this field
            },
            # ... other stems
        ]
    }

    return response


if __name__ == '__main__':
    # Test the waveform generator
    generator = WaveformGenerator(sample_size=100)

    # Test with a single file
    test_audio = 'path/to/test/audio.mp3'
    waveform = generator.generate_waveform(test_audio)

    print(f"Generated waveform with {len(waveform)} samples")
    print(f"Sample data: {waveform[:10]}...")  # Print first 10 values
