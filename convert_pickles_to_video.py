"""Convert pickle files containing frames to a video file."""

import argparse
import pickle
import sys
from pathlib import Path

import cv2  # type: ignore
import numpy as np


def create_mock_dimos_module():
    """Create a mock dimos module to satisfy pickle imports."""
    import types
    
    # Create a mock module
    mock_module = types.ModuleType('dimos')
    sys.modules['dimos'] = mock_module
    
    # Create a generic class that can hold any data
    class GenericData:
        def __init__(self, *args, **kwargs):
            self._args = args
            self._kwargs = kwargs
            # Store numpy arrays if present
            for arg in args:
                if isinstance(arg, np.ndarray):
                    self._array = arg
    
    # Add the class to the module
    mock_module.GenericData = GenericData
    
    # Try to handle common class names that might be in dimos
    for class_name in ['Frame', 'Image', 'Data', 'FrameData']:
        setattr(mock_module, class_name, GenericData)


class SafeUnpickler(pickle.Unpickler):
    """Custom unpickler that handles missing modules gracefully."""
    
    def find_class(self, module, name):
        """Override to handle missing modules."""
        # Handle missing dimos module
        if module == 'dimos' or module.startswith('dimos.'):
            # Create mock module if it doesn't exist
            if 'dimos' not in sys.modules:
                create_mock_dimos_module()
            # Try to get the class from the mock module
            try:
                dimos_module = sys.modules['dimos']
                if hasattr(dimos_module, name):
                    return getattr(dimos_module, name)
                # Return generic class
                return dimos_module.GenericData
            except Exception:
                # Fallback to generic class
                class GenericData:
                    def __init__(self, *args, **kwargs):
                        self._args = args
                        self._kwargs = kwargs
                return GenericData
        
        # For other modules, try normal import
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError, ImportError):
            # If module is missing, create a dummy class
            class DummyClass:
                def __init__(self, *args, **kwargs):
                    self._args = args
                    self._kwargs = kwargs
            return DummyClass


def extract_numpy_arrays(obj):
    """Recursively extract numpy arrays from an object."""
    arrays = []
    
    if isinstance(obj, np.ndarray):
        arrays.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            arrays.extend(extract_numpy_arrays(item))
    elif isinstance(obj, dict):
        for value in obj.values():
            arrays.extend(extract_numpy_arrays(value))
    elif hasattr(obj, '__dict__'):
        for value in obj.__dict__.values():
            arrays.extend(extract_numpy_arrays(value))
    
    return arrays


def load_pickle_frame(pickle_path: Path) -> tuple[float, np.ndarray]:
    """
    Load a pickle file containing frame data.
    
    Args:
        pickle_path: Path to pickle file
        
    Returns:
        Tuple of (timestamp, image_array) where image is (H, W, 3) uint8 RGB
    """
    # Create mock dimos module before loading
    create_mock_dimos_module()
    
    # Try standard pickle loading first
    try:
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
    except (ModuleNotFoundError, ImportError, AttributeError):
        # If that fails, try with safe unpickler
        try:
            with open(pickle_path, 'rb') as f:
                unpickler = SafeUnpickler(f)
                data = unpickler.load()
        except Exception as e2:
            raise ValueError(f"Failed to load {pickle_path}: {e2}")
    
    # Handle the data structure - try multiple strategies
    # Strategy 1: Direct tuple
    if isinstance(data, tuple) and len(data) >= 2:
        timestamp = data[0]
        image = data[1]
        if isinstance(image, np.ndarray):
            return float(timestamp), image
    
    # Strategy 2: Extract numpy arrays from object
    arrays = extract_numpy_arrays(data)
    if len(arrays) >= 1:
        # Find the largest array (likely the image)
        image = max(arrays, key=lambda a: a.size if hasattr(a, 'size') else 0)
        # Try to find timestamp - look for float in the data
        if isinstance(data, tuple) and len(data) >= 1:
            timestamp = data[0] if isinstance(data[0], (int, float)) else 0.0
        else:
            timestamp = 0.0
        return float(timestamp), image
    
    # Strategy 3: Check for common attribute names
    if hasattr(data, '__dict__'):
        for attr in ['data', 'frame', 'image', 'img', '_array']:
            if hasattr(data, attr):
                val = getattr(data, attr)
                if isinstance(val, np.ndarray):
                    timestamp = getattr(data, 'timestamp', 0.0)
                    if not isinstance(timestamp, (int, float)):
                        timestamp = 0.0
                    return float(timestamp), val
                elif isinstance(val, tuple) and len(val) >= 2:
                    return float(val[0]), val[1]
    
    raise ValueError(f"Could not extract image data from {pickle_path}. Data type: {type(data)}")


def convert_pickles_to_video(
    input_dir: Path,
    output_path: Path,
    fps: float = 30.0,
    frame_pattern: str = "*.pickle"
) -> None:
    """
    Convert pickle files containing frames to a video file.
    
    Args:
        input_dir: Directory containing pickle files
        output_path: Output video file path (.mp4)
        fps: Frames per second for output video
        frame_pattern: Glob pattern for pickle files
    """
    # Find all pickle files and sort by number
    pickle_files = sorted(
        input_dir.glob(frame_pattern),
        key=lambda p: int(p.stem)  # Sort by numeric filename
    )
    
    if not pickle_files:
        raise ValueError(f"No pickle files found in {input_dir}")
    
    print(f"Found {len(pickle_files)} pickle files")
    print(f"First file: {pickle_files[0].name}")
    print(f"Last file: {pickle_files[-1].name}")
    
    # Load first frame to get dimensions
    _, first_image = load_pickle_frame(pickle_files[0])
    height, width = first_image.shape[:2]
    
    print(f"Frame dimensions: {width}x{height}")
    print(f"Output FPS: {fps}")
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")
    
    # Process each pickle file
    for i, pickle_file in enumerate(pickle_files):
        try:
            timestamp, image = load_pickle_frame(pickle_file)
            
            # Convert RGB to BGR for OpenCV
            if image.shape[2] == 3:
                # Assume RGB, convert to BGR
                image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                image_bgr = image
            
            # Write frame
            out.write(image_bgr)
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(pickle_files)} frames...")
                
        except Exception as e:
            print(f"Error processing {pickle_file.name}: {e}")
            continue
    
    # Release video writer
    out.release()
    
    print(f"\nVideo saved to: {output_path}")
    print(f"Total frames: {len(pickle_files)}")
    print(f"Video duration: {len(pickle_files) / fps:.2f} seconds")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Convert pickle files containing frames to a video file"
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing pickle files"
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output video file path (default: input_dir/video.mp4)"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Frames per second for output video (default: 30.0)"
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.pickle",
        help="Glob pattern for pickle files (default: *.pickle)"
    )
    
    args = parser.parse_args()
    
    # Set default output path if not provided
    if args.output is None:
        args.output = args.input_dir / "video.mp4"
    
    # Ensure output directory exists
    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert
    convert_pickles_to_video(
        input_dir=args.input_dir,
        output_path=args.output,
        fps=args.fps,
        frame_pattern=args.pattern
    )


if __name__ == "__main__":
    main()

