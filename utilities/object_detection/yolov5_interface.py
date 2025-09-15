import torch
import cv2
import numpy as np
from PIL import Image
import logging
import time
import sys
from pathlib import Path
from typing import Union, List, Tuple, Optional, Dict, Any

import pathlib
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

# Add local yolov5 to Python path
yolov5_path = Path(__file__).parent / "yolov5"
print(f"yolov5_path: {yolov5_path}")  # <— Added to display path value
if yolov5_path.exists():
    sys.path.insert(0, str(yolov5_path))
    print(f"Using local YOLOv5 from: {yolov5_path}")
else:
    print("Local yolov5 folder not found, will try torch.hub as fallback")


class YOLOv5ModelWrapper:
    """
    A wrapper class for YOLOv5 models to provide a clean interface for loading and inference.
    """

    def __init__(self, model_path: str, device: str = 'auto', conf_threshold: float = 0.25,
                 iou_threshold: float = 0.45, warmup: bool = True):
        """
        Initialize the YOLOv5 model wrapper.

        Args:
            model_path (str): Path to the YOLOv5 model file (.pt)
            device (str): Device to run inference on ('cpu', 'cuda', 'auto')
            conf_threshold (float): Confidence threshold for detections
            iou_threshold (float): IoU threshold for NMS
            warmup (bool): Perform model warmup for faster first prediction
        """
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self.device = self._get_device(device)

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Load the model
        self.load_model()

        # Warm up model if requested
        if warmup:
            self._warmup()

    def _get_device(self, device: str) -> str:
        """Determine the best device to use."""
        if device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return device

    def _get_torch_device(self) -> torch.device:
        """Get torch device object."""
        return torch.device(self.device)

    def load_model(self) -> None:
        """Load the YOLOv5 model using local installation or torch.hub as fallback."""
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model file not found: {self.model_path}")

            # Try loading with local YOLOv5 first
            if self._try_local_yolov5():
                return

            # Fallback to torch.hub method
            self._try_torch_hub_loading()

        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise

    def _try_local_yolov5(self) -> bool:
        """Try to load model using local YOLOv5 installation."""
        try:
            yolov5_path = Path(__file__).parent / "yolov5"
            if not yolov5_path.exists():
                return False

            self.logger.info("Attempting to load model using local YOLOv5...")

            # Import YOLOv5 modules from local installation
            try:
                from models.common import DetectMultiBackend
                from utils.general import check_img_size, non_max_suppression, scale_boxes
                from utils.plots import Annotator, colors
                from utils.torch_utils import select_device
            except ImportError as e:
                self.logger.warning(f"Could not import local YOLOv5 modules: {e}")
                return False

            # Load model using local YOLOv5
            torch_device = self._get_torch_device()
            self.model = DetectMultiBackend(str(self.model_path), device=torch_device)
            self.model.eval()

            # Create wrapper to make it compatible with our interface
            self.model = self._create_local_yolov5_wrapper(self.model)

            self.logger.info(f"Model loaded successfully using local YOLOv5 on {self.device}")
            self.logger.info(f"Model classes: {self.model.names}")

            return True

        except Exception as e:
            self.logger.warning(f"Local YOLOv5 loading failed: {e}")
            return False

    def _try_torch_hub_loading(self) -> None:
        """Try loading using torch.hub as fallback."""
        try:
            # Try to clear cache if it exists to avoid path issues
            self._clear_torch_hub_cache()

            # Load YOLOv5 model using torch.hub with force_reload
            self.logger.info("Loading YOLOv5 model using torch.hub...")
            self.model = torch.hub.load('ultralytics/yolov5', 'custom',
                                        path=str(self.model_path),
                                        force_reload=True,
                                        trust_repo=True)

            # Configure model settings
            self.model.to(self.device)
            self.model.conf = self.conf_threshold
            self.model.iou = self.iou_threshold

            self.logger.info(f"Model loaded successfully using torch.hub on {self.device}")
            self.logger.info(f"Model classes: {self.model.names}")

        except Exception as e:
            self.logger.error(f"Torch.hub loading failed: {e}")
            raise RuntimeError(f"All loading methods failed. Error: {e}")

    def _clear_torch_hub_cache(self) -> None:
        """Clear torch hub cache to avoid path-related issues."""
        try:
            import shutil
            hub_dir = torch.hub.get_dir()
            cache_path = Path(hub_dir) / "ultralytics_yolov5_master"
            if cache_path.exists():
                shutil.rmtree(cache_path)
                self.logger.info("Cleared torch hub cache")
        except Exception as e:
            self.logger.warning(f"Could not clear cache: {e}")

    def _create_local_yolov5_wrapper(self, model):
        """Create a wrapper to make local YOLOv5 model compatible with our interface."""

        class LocalYOLOv5Wrapper:
            def __init__(self, model, parent_wrapper):
                self.model = model
                self.parent = parent_wrapper
                self.names = model.names if hasattr(model, 'names') else {}
                self.conf = parent_wrapper.conf_threshold
                self.iou = parent_wrapper.iou_threshold

                # Import necessary functions
                try:
                    from utils.general import non_max_suppression, scale_coords
                    from utils.augmentations import letterbox
                    self.non_max_suppression = non_max_suppression
                    self.scale_coords = scale_coords  # Changed from scale_boxes
                    self.letterbox = letterbox
                except ImportError:
                    try:
                        # Try alternative imports for different YOLOv5 versions
                        from utils.general import non_max_suppression, scale_boxes
                        from utils.augmentations import letterbox
                        self.non_max_suppression = non_max_suppression
                        self.scale_coords = scale_boxes
                        self.letterbox = letterbox
                    except ImportError:
                        self.parent.logger.warning("Could not import some YOLOv5 utilities")

            def __call__(self, source):
                """Run inference on source."""
                # Handle different input types
                if isinstance(source, str):
                    # Load image from path
                    img = cv2.imread(source)
                    if img is None:
                        raise ValueError(f"Could not load image from {source}")
                elif isinstance(source, np.ndarray):
                    img = source.copy()
                else:
                    # Convert PIL to opencv
                    img = cv2.cvtColor(np.array(source), cv2.COLOR_RGB2BGR)

                # Store original image shape
                original_shape = img.shape

                # Preprocess image
                img_processed = self._preprocess_image(img)

                # Run inference
                with torch.no_grad():
                    pred = self.model(img_processed, augment=False, visualize=False)

                # Post-process predictions
                if hasattr(self, 'non_max_suppression'):
                    pred = self.non_max_suppression(pred, self.conf, self.iou, max_det=1000)

                # Create results object
                results = self._create_results_object(pred, img, img_processed.shape[2:], original_shape)
                return [results]  # Return as list to match YOLOv5 interface

            def _preprocess_image(self, img):
                """Preprocess image for inference."""
                # Resize and pad image
                if hasattr(self, 'letterbox'):
                    img_processed = self.letterbox(img, 640, stride=32, auto=True)[0]
                else:
                    img_processed = cv2.resize(img, (640, 640))

                # Convert to tensor
                img_processed = img_processed.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
                img_processed = np.ascontiguousarray(img_processed)
                img_processed = torch.from_numpy(img_processed).to(self.model.device)
                img_processed = img_processed.float() / 255.0  # 0 - 255 to 0.0 - 1.0

                if len(img_processed.shape) == 3:
                    img_processed = img_processed[None]  # expand for batch dim

                return img_processed

            def _create_results_object(self, pred, original_img, processed_shape, original_shape):
                """Create a results object compatible with YOLOv5 interface."""

                class SimpleResults:
                    def __init__(self, pred, original_img, names, scale_func, processed_shape, original_shape):
                        self.pred = pred
                        self.imgs = [original_img]
                        self.names = names
                        self.scale_func = scale_func
                        self.processed_shape = processed_shape
                        self.original_shape = original_shape
                        self._process_predictions()
                        # Create processed detections for easy access
                        self._create_processed_detections()

                    def _process_predictions(self):
                        """Process predictions to extract boxes."""
                        if len(self.pred) > 0 and self.pred[0] is not None:
                            det = self.pred[0]
                            if len(det):
                                # Scale boxes back to original image size
                                if self.scale_func is not None:
                                    try:
                                        det[:, :4] = self.scale_func(self.processed_shape, det[:, :4],
                                                                     self.original_shape).round()
                                    except:
                                        # Fallback: simple scaling
                                        h_scale = self.original_shape[0] / self.processed_shape[0]
                                        w_scale = self.original_shape[1] / self.processed_shape[1]
                                        det[:, [0, 2]] *= w_scale  # x coordinates
                                        det[:, [1, 3]] *= h_scale  # y coordinates

                                self.boxes_data = det.cpu().numpy()
                            else:
                                self.boxes_data = np.array([])
                        else:
                            self.boxes_data = np.array([])

                    def _create_processed_detections(self):
                        """Create processed detections in the expected format."""
                        self.processed_detections = []

                        if len(self.boxes_data) > 0:
                            for det in self.boxes_data:
                                x1, y1, x2, y2, conf, cls = det[:6]
                                class_name = self.names.get(int(cls), f'class_{int(cls)}')

                                self.processed_detections.append({
                                    'class_id': int(cls),
                                    'class_name': class_name,
                                    'confidence': float(conf),
                                    'bbox': {
                                        'x1': float(x1),
                                        'y1': float(y1),
                                        'x2': float(x2),
                                        'y2': float(y2)
                                    }
                                })

                    def pandas(self):
                        """Return pandas-style results."""

                        class PandasResults:
                            def __init__(self, boxes_data, names):
                                self.xyxy = [self._create_dataframe(boxes_data, names)]

                            def _create_dataframe(self, boxes_data, names):
                                """Create a simple DataFrame-like object."""
                                try:
                                    import pandas as pd

                                    if len(boxes_data) == 0:
                                        return pd.DataFrame(
                                            columns=['xmin', 'ymin', 'xmax', 'ymax', 'confidence', 'class', 'name'])

                                    data = []
                                    for det in boxes_data:
                                        x1, y1, x2, y2, conf, cls = det[:6]
                                        class_name = names.get(int(cls), f'class_{int(cls)}')
                                        data.append({
                                            'xmin': x1, 'ymin': y1, 'xmax': x2, 'ymax': y2,
                                            'confidence': conf, 'class': int(cls), 'name': class_name
                                        })

                                    return pd.DataFrame(data)
                                except ImportError:
                                    # Fallback if pandas not available
                                    class SimpleDataFrame:
                                        def __init__(self, data, names):
                                            self.data = []
                                            if len(data) > 0:
                                                for det in data:
                                                    x1, y1, x2, y2, conf, cls = det[:6]
                                                    class_name = names.get(int(cls), f'class_{int(cls)}')
                                                    row = type('Row', (), {
                                                        'xmin': x1, 'ymin': y1, 'xmax': x2, 'ymax': y2,
                                                        'confidence': conf, 'class': int(cls), 'name': class_name
                                                    })()
                                                    self.data.append(row)

                                        def iterrows(self):
                                            for i, row in enumerate(self.data):
                                                yield i, row

                                    return SimpleDataFrame(boxes_data, names)

                        return PandasResults(self.boxes_data, self.names)

                    def save(self, save_dir="runs/detect"):
                        """Save results."""
                        # Simple save implementation
                        save_path = Path(save_dir)
                        save_path.mkdir(parents=True, exist_ok=True)
                        print(f"Results would be saved to {save_path}")

                scale_func = getattr(self, 'scale_coords', None)
                return SimpleResults(pred, original_img, self.names, scale_func, processed_shape, original_shape)

            def to(self, device):
                """Move model to device."""
                if hasattr(self.model, 'to'):
                    self.model.to(device)
                return self

        return LocalYOLOv5Wrapper(model, self)

    def _warmup(self, img_size: Tuple[int, int] = (640, 640)) -> None:
        """Warm up model with dummy input for faster first prediction."""
        try:
            dummy_img = np.random.randint(0, 255, (img_size[1], img_size[0], 3), dtype=np.uint8)
            _ = self.predict(dummy_img, verbose=False)
            self.logger.info("Model warmed up successfully")
        except Exception as e:
            self.logger.warning(f"Warmup failed: {e}")

    def predict(self, source: Union[str, np.ndarray, Image.Image],
                save_results: bool = False, save_path: Optional[str] = None,
                verbose: bool = True) -> Dict[str, Any]:
        """
        Run inference on the input source.

        Args:
            source: Input source (image path, numpy array, or PIL Image)
            save_results: Whether to save the results
            save_path: Path to save results (optional)
            verbose: Whether to print prediction info

        Returns:
            Dictionary containing detection results
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Validate numpy array input
        if isinstance(source, np.ndarray):
            if len(source.shape) != 3 or source.shape[2] != 3:
                raise ValueError("Numpy array must have shape (H, W, 3)")

        try:
            # Run inference
            results = self.model(source)

            # Process results
            processed_results = self._process_results(results)

            # Save results if requested
            if save_results:
                self._save_results(results, save_path)

            if verbose and processed_results['detections']:
                self.logger.info(f"Found {len(processed_results['detections'])} detections")

            return processed_results

        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            raise

    def _process_results(self, results) -> Dict[str, Any]:
        """Process raw model results into a structured format."""
        processed = {
            'detections': [],
            'image_shape': None,
            'inference_time': getattr(results, 't', [None])[0] if hasattr(results, 't') else None
        }

        try:
            # Handle different result types
            if isinstance(results, list) and len(results) > 0:
                # Local YOLOv5 results (our custom wrapper)
                result = results[0]  # Get first result

                # Check if it has our custom processed_detections attribute
                if hasattr(result, 'processed_detections'):
                    processed['detections'] = result.processed_detections
                    if hasattr(result, 'imgs') and len(result.imgs) > 0:
                        processed['image_shape'] = result.imgs[0].shape
                    return processed

                # Otherwise try pandas method
                if hasattr(result, 'pandas'):
                    pandas_result = result.pandas().xyxy[0]

                    for _, detection in pandas_result.iterrows():
                        # Handle both pandas DataFrame and custom objects
                        class_id = detection.get('class', getattr(detection, 'class', 0))
                        class_name = detection.get('name', getattr(detection, 'name', 'unknown'))
                        confidence = detection.get('confidence', getattr(detection, 'confidence', 0.0))
                        xmin = detection.get('xmin', getattr(detection, 'xmin', 0))
                        ymin = detection.get('ymin', getattr(detection, 'ymin', 0))
                        xmax = detection.get('xmax', getattr(detection, 'xmax', 0))
                        ymax = detection.get('ymax', getattr(detection, 'ymax', 0))

                        processed['detections'].append({
                            'class_id': int(class_id),
                            'class_name': str(class_name),
                            'confidence': float(confidence),
                            'bbox': {
                                'x1': float(xmin),
                                'y1': float(ymin),
                                'x2': float(xmax),
                                'y2': float(ymax)
                            }
                        })

                    # Get image shape if available
                    if hasattr(result, 'imgs') and len(result.imgs) > 0:
                        processed['image_shape'] = result.imgs[0].shape

            else:
                # Standard YOLOv5 results (from torch.hub)
                for result in results.pandas().xyxy:
                    for _, detection in result.iterrows():
                        processed['detections'].append({
                            'class_id': int(detection['class']),
                            'class_name': detection['name'],
                            'confidence': float(detection['confidence']),
                            'bbox': {
                                'x1': float(detection['xmin']),
                                'y1': float(detection['ymin']),
                                'x2': float(detection['xmax']),
                                'y2': float(detection['ymax'])
                            }
                        })

                # Get image shape if available
                if hasattr(results, 'imgs') and len(results.imgs) > 0:
                    processed['image_shape'] = results.imgs[0].shape

        except Exception as e:
            self.logger.warning(f"Error processing results: {e}")
            # Return empty results as fallback
            processed = {
                'detections': [],
                'image_shape': None,
                'inference_time': None
            }

        return processed

    def _save_results(self, results, save_path: Optional[str] = None) -> None:
        """Save detection results."""
        if save_path is None:
            save_path = "runs/detect"

        # Save using YOLOv5's built-in save functionality
        results.save(save_dir=save_path)
        self.logger.info(f"Results saved to {save_path}")

    def draw_results(
            self,
            image: np.ndarray,
            results: Dict[str, Any],
            thickness: int = 2,
            font_scale: float = 0.5
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on image.

        Args:
            image (np.ndarray): Original image
            results (Dict): Prediction results from predict()
            thickness (int): Box line thickness
            font_scale (float): Text font scale

        Returns:
            np.ndarray: Image with drawn detections
        """
        img_copy = image.copy()

        for detection in results['detections']:
            bbox = detection['bbox']
            x1, y1, x2, y2 = int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2'])
            confidence = detection['confidence']
            class_name = detection['class_name']

            # Draw bounding box
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), thickness)

            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]

            # Background for text
            cv2.rectangle(
                img_copy,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                (0, 255, 0),
                -1
            )

            # Text
            cv2.putText(
                img_copy,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                thickness
            )

        return img_copy

    def predict_batch(self, sources: List[Union[str, np.ndarray, Image.Image]],
                      batch_size: int = 16) -> List[Dict[str, Any]]:
        """
        Run inference on multiple sources.

        Args:
            sources: List of input sources
            batch_size: Batch size for processing

        Returns:
            List of detection results for each source
        """
        results = []

        for i in range(0, len(sources), batch_size):
            batch = sources[i:i + batch_size]

            try:
                batch_results = self.model(batch)
                for result in batch_results:
                    processed = self._process_results([result])
                    results.append(processed)

            except Exception as e:
                self.logger.error(f"Batch prediction failed for batch {i // batch_size + 1}: {e}")
                # Add empty results for failed batch
                for _ in batch:
                    results.append({'detections': [], 'image_shape': None, 'inference_time': None})

        return results

    def visualize_predictions(self, source: Union[str, np.ndarray, Image.Image],
                              show: bool = True, save_path: Optional[str] = None,
                              thickness: int = 2, font_scale: float = 0.5) -> np.ndarray:
        """
        Visualize predictions on the input image.

        Args:
            source: Input source
            show: Whether to display the image
            save_path: Path to save the visualization
            thickness: Box line thickness
            font_scale: Text font scale

        Returns:
            Image with drawn detections
        """
        # Load image if it's a path
        if isinstance(source, str):
            image = cv2.imread(source)
            if image is None:
                raise ValueError(f"Could not load image from {source}")
        elif isinstance(source, np.ndarray):
            image = source.copy()
        else:
            # Convert PIL to opencv format
            image = cv2.cvtColor(np.array(source), cv2.COLOR_RGB2BGR)

        # Get predictions
        results = self.predict(source, verbose=False)

        # Draw results using the new draw_results method
        rendered = self.draw_results(image, results, thickness=thickness, font_scale=font_scale)

        if save_path:
            cv2.imwrite(save_path, rendered)
            self.logger.info(f"Visualization saved to {save_path}")

        if show:
            cv2.imshow("YOLOv5 Predictions", rendered)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return rendered

    def update_thresholds(self, conf_threshold: Optional[float] = None,
                          iou_threshold: Optional[float] = None) -> None:
        """Update confidence and IoU thresholds."""
        if conf_threshold is not None:
            self.conf_threshold = conf_threshold
            if self.model:
                self.model.conf = conf_threshold

        if iou_threshold is not None:
            self.iou_threshold = iou_threshold
            if self.model:
                self.model.iou = iou_threshold

        self.logger.info(f"Updated thresholds - Conf: {self.conf_threshold}, IoU: {self.iou_threshold}")

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if self.model is None:
            return {"error": "Model not loaded"}

        return {
            "model_path": str(self.model_path),
            "device": self.device,
            "class_names": self.model.names,
            "num_classes": len(self.model.names),
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold
        }

    def video_test(
            self,
            video_path: str,
            conf: Optional[float] = None,
            iou: Optional[float] = None,
            thickness: int = 2,
            font_scale: float = 0.5,
            window_name: str = "YOLOv5 Video Test",
            fps_limit: Optional[int] = None,
            window_scale: float = 1.0,
            resize_input: Optional[Tuple[int, int]] = None
    ) -> None:
        """
        Test YOLO model on video file and display results in real-time.

        Args:
            video_path (str): Path to input video file (.mp4, .avi, etc.)
            conf (float): Confidence threshold (uses model default if None)
            iou (float): IoU threshold (uses model default if None)
            thickness (int): Box line thickness
            font_scale (float): Text font scale
            window_name (str): CV2 window name
            fps_limit (int): Limit FPS for display (None for original speed)
            window_scale (float): Scale factor for display window
            resize_input: Resize input frames to (width, height) before processing
        """
        # Use model defaults if not specified
        if conf is None:
            conf = self.conf_threshold
        if iou is None:
            iou = self.iou_threshold

        # Temporarily update model thresholds
        original_conf = self.conf_threshold
        original_iou = self.iou_threshold
        self.update_thresholds(conf, iou)

        # Open video
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Error opening video file: {video_path}")

        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Video info:")
        print(f"  Resolution: {width}x{height}")
        print(f"  Display size: {int(width * window_scale)}x{int(height * window_scale)} (scale: {window_scale}x)")
        print(f"  FPS: {original_fps:.2f}")
        print(f"  Total frames: {total_frames}")
        print(f"  Duration: {total_frames / original_fps:.2f}s")
        print(f"\nControls:")
        print(f"  Press 'q' to quit")
        print(f"  Press 'p' to pause/resume")
        print(f"  Press 's' to save current frame")
        print(f"\nDisplay Info:")
        print(f"  Video FPS: Original video frame rate")
        print(f"  Real FPS: Actual processing speed (green)")
        print(f"  Pred: Prediction time in ms (yellow)")

        # Calculate delay for FPS control
        if fps_limit:
            delay = int(1000 / fps_limit)  # ms
        else:
            delay = int(1000 / original_fps)  # ms

        frame_count = 0
        paused = False

        # FPS calculation variables
        fps_calc_frames = 30  # Calculate FPS over last 30 frames
        frame_times = []
        pred_times = []

        try:
            while True:
                if not paused:
                    ret, frame = cap.read()

                    if resize_input is not None:
                        frame = cv2.resize(frame, resize_input)

                    if not ret:
                        print("End of video or failed to read frame")
                        break

                    frame_count += 1
                    frame_start_time = time.time()

                    # Run YOLO prediction with timing
                    pred_start_time = time.time()
                    results = self.predict(frame, verbose=False)
                    pred_end_time = time.time()
                    prediction_time = (pred_end_time - pred_start_time) * 1000  # Convert to ms

                    # Draw results on frame
                    frame_with_detections = self.draw_results(
                        frame,
                        results,
                        thickness=thickness,
                        font_scale=font_scale
                    )

                    frame_end_time = time.time()
                    total_frame_time = frame_end_time - frame_start_time

                    # Update timing lists
                    pred_times.append(prediction_time)
                    frame_times.append(total_frame_time)

                    # Keep only last N frames for FPS calculation
                    if len(frame_times) > fps_calc_frames:
                        frame_times.pop(0)
                        pred_times.pop(0)

                    # Calculate real FPS and average prediction time
                    if len(frame_times) > 1:
                        avg_frame_time = sum(frame_times) / len(frame_times)
                        real_fps = 1.0 / avg_frame_time
                        avg_pred_time = sum(pred_times) / len(pred_times)
                    else:
                        real_fps = 0
                        avg_pred_time = prediction_time

                    # Add frame info
                    info_text = f"Frame: {frame_count}/{total_frames} | Objects: {len(results['detections'])}"
                    cv2.putText(
                        frame_with_detections,
                        info_text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )

                    # Add FPS info (original video FPS)
                    fps_text = f"Video FPS: {original_fps:.1f}"
                    cv2.putText(
                        frame_with_detections,
                        fps_text,
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )

                    # Add real processing FPS
                    real_fps_text = f"Real FPS: {real_fps:.1f}"
                    cv2.putText(
                        frame_with_detections,
                        real_fps_text,
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),  # Green color for real FPS
                        2
                    )

                    # Add prediction time
                    pred_time_text = f"Pred: {avg_pred_time:.1f}ms"
                    cv2.putText(
                        frame_with_detections,
                        pred_time_text,
                        (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),  # Yellow color for prediction time
                        2
                    )

                # Scale frame for display if needed
                if window_scale != 1.0:
                    display_height = int(frame_with_detections.shape[0] * window_scale)
                    display_width = int(frame_with_detections.shape[1] * window_scale)
                    frame_display = cv2.resize(frame_with_detections, (display_width, display_height))
                else:
                    frame_display = frame_with_detections

                # Display frame
                cv2.imshow(window_name, frame_display)

                # Handle keyboard input
                key = cv2.waitKey(delay) & 0xFF

                if key == ord('q'):
                    print("Quitting...")
                    break
                elif key == ord('p'):
                    paused = not paused
                    print(f"{'Paused' if paused else 'Resumed'}")
                elif key == ord('s'):
                    save_path = f"frame_{frame_count:06d}.jpg"
                    cv2.imwrite(save_path, frame_with_detections)
                    print(f"Saved frame to {save_path}")

        except KeyboardInterrupt:
            print("\nInterrupted by user")

        finally:
            # Clean up
            cap.release()
            cv2.destroyAllWindows()
            # Restore original thresholds
            self.update_thresholds(original_conf, original_iou)
            print("Video test completed")


# Example usage and testing
if __name__ == "__main__":
    # Example usage with local YOLOv5
    test_video = r"C:\Users\youss\Documents\test\reference_rotated_ccw.mov"

    try:
        # Initialize the wrapper with your model
        model_wrapper = YOLOv5ModelWrapper(
            model_path="C:/Users/youss/Documents/test/best_last.pt",  # Your model path
            device="auto",
            conf_threshold=0.9,
            iou_threshold=0.45,
            warmup=True  # Warm up model for faster inference
        )

        # Get model information
        model_info = model_wrapper.get_model_info()
        print("Model Info:", model_info)

        # Example prediction on an image
        # results = model_wrapper.predict("path/to/your/image.jpg")
        # print("Detections:", results['detections'])

        # Example visualization with custom drawing
        # image = cv2.imread("path/to/your/image.jpg")
        # results = model_wrapper.predict(image)
        # drawn_image = model_wrapper.draw_results(image, results)
        # cv2.imshow("Detections", drawn_image)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        # Example video testing (uncomment to use)
        model_wrapper.video_test(
            video_path=test_video,
            conf=0.6,
            iou=0.45,
            fps_limit=30,
            thickness=2,
            font_scale=0.5,
            window_scale=0.5  # Scale display to 50% for large videos
        )

        # Example batch prediction
        # image_paths = ["image1.jpg", "image2.jpg", "image3.jpg"]
        # batch_results = model_wrapper.predict_batch(image_paths)

    except Exception as e:
        print(f"Error: {e}")
        print("\nTroubleshooting steps:")
        print("1. Make sure yolov5 folder is in the same directory as this script")
        print("2. Install YOLOv5 requirements:")
        print("   cd yolov5")
        print("   pip install -r requirements.txt")
        print("\n3. Install additional packages:")
        print("   pip install torch torchvision")
        print("   pip install opencv-python pillow pandas")
        print("\n4. If still failing, try:")
        print("   pip install ultralytics==8.0.196")