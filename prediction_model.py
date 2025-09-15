import numpy as np
import cv2
import datetime
import logging
from pathlib import Path
from enum import IntEnum
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple, NamedTuple
from contextlib import contextmanager
from utilities.object_detection.yolo11_interface import YOLOv11Predictor
from utilities.object_detection.yolov5_interface import YOLOv5ModelWrapper

import time
# --- calibration -------------------------------------------------
MM_PER_PIXEL = 0.24   # ← change to your real calibration value
MIN_SIZE_MM    = 19          # lower acceptable size
MAX_SIZE_MM    = 25          # upper acceptable size
# -----------------------------------------------------------------


class ModelType(IntEnum):
    """Model types for detection system."""
    YOLOV5 = 5
    YOLOV11 = 11


class TriggerType(IntEnum):
    """Trigger types for detection system."""
    CAMERA = 1
    SENSOR = 2


@dataclass
class CountingConfig:
    """Configuration for counting parameters."""
    iou_threshold: float = 0.45
    max_detections: int = 500
    line_thickness: int = 2
    roi_weight: float = 0.02
    count_point_multiplier: float = 1.1

    def __post_init__(self):
        """Validate configuration parameters."""
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("IoU threshold must be between 0.0 and 1.0")
        if self.max_detections <= 0:
            raise ValueError("Max detections must be positive")
        if self.line_thickness <= 0:
            raise ValueError("Line thickness must be positive")
        if not 0.0 <= self.roi_weight <= 0.5:
            raise ValueError("ROI weight must be between 0.0 and 0.5")


class WrapDetectionResult(NamedTuple):
    """Simplified detection result for wrap bread."""
    coordinates: Tuple[int, int, int, int]
    confidence: float
    is_in_counting_zone: bool


class CountResult(NamedTuple):
    """Wrap bread counting result."""
    total: int
    in_zone: int
    out_zone: int


class Colors:
    """Color constants for annotations."""
    GREEN = (0, 255, 0)  # In counting zone
    ORANGE = (0, 165, 255)  # Out of counting zone
    BLUE = (255, 0, 0)  # Tray
    WHITE = (255, 255, 255)  # Text
    BLACK = (0, 0, 0)  # Text background
    RED = (0, 0, 255)  # Alerts/Triggers


class WrapBreadCounter:
    """
    Production-ready Wrap Bread counting system for VERTICAL movement.

    Optimized for wraps moving vertically (top to bottom or bottom to top).
    Counting zones are horizontal lines instead of vertical ones.
    Supports both YOLOv5 and YOLOv11 models.
    """

    def __init__(self,
                 weights_path: str,
                 model_type: ModelType = ModelType.YOLOV11,
                 config: Optional[CountingConfig] = None,
                 device: str = "auto",
                 debug: bool = False):
        """
        Initialize Wrap Bread counter.

        Args:
            weights_path: Path to YOLO weights file
            model_type: Type of YOLO model (YOLOv5 or YOLOv11)
            config: Counting configuration
            device: Device for inference
            debug: Enable debug mode
        """
        self.logger = self._setup_logging()
        self.MM_PER_PIXEL = MM_PER_PIXEL  # may be overwritten later
        self.MIN_SIZE_MM = MIN_SIZE_MM
        self.MAX_SIZE_MM = MAX_SIZE_MM
        # Validate and store weights path
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        # Store model type
        self.model_type = model_type

        # Configuration
        self.config = config or CountingConfig()

        # State management
        self.look_for_wraps = True
        self.trigger_type = TriggerType.SENSOR if not debug else TriggerType.CAMERA
        self.view_img = False
        self.annotate = True
        self.hide_labels = False
        self.hide_conf = False

        # Initialize predictor with error handling
        try:
            self.predictor = self._load_model(model_type, device)
            self.class_names = self._get_class_names()
            self.logger.info(f"Wrap Bread model loaded with {len(self.class_names)} classes using {model_type.name}")

            # Validate expected classes
            self._validate_model_classes()

        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise

    def _load_model(self, model_type: ModelType, device: str):
        """Load the appropriate YOLO model."""
        if model_type == ModelType.YOLOV11:
            try:
                return YOLOv11Predictor(
                    weight_path=str(self.weights_path),
                    device=device,
                    half=True
                )
            except ImportError:
                raise ImportError("YOLOv11Predictor not found. Make sure yolo11_interface.py is available.")

        elif model_type == ModelType.YOLOV5:
            try:
                return YOLOv5ModelWrapper(
                    model_path=str(self.weights_path),
                    device=device,
                    conf_threshold=0.25,
                    iou_threshold=0.45,
                    warmup=True
                )
            except ImportError:
                raise ImportError("YOLOv5ModelWrapper not found. Make sure yolov5_interface.py is available.")

        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    def _get_class_names(self) -> Dict:
        """Get class names from the loaded model."""
        if self.model_type == ModelType.YOLOV11:
            return self.predictor.model.names
        elif self.model_type == ModelType.YOLOV5:
            model_info = self.predictor.get_model_info()
            return model_info.get('class_names', {})
        else:
            return {}

    def _predict(self, image: np.ndarray, conf_threshold: float) -> Dict:
        """Run prediction using the appropriate model."""
        if self.model_type == ModelType.YOLOV11:
            return self.predictor.predict(
                image,
                conf=conf_threshold,
                iou=self.config.iou_threshold,
                max_det=self.config.max_detections,
                verbose=False
            )
        elif self.model_type == ModelType.YOLOV5:
            # YOLOv5 wrapper returns different format
            yolo5_results = self.predictor.predict(image, verbose=False)

            # Convert YOLOv5 results to YOLOv11 format
            converted_results = {
                'boxes': [],
                'scores': [],
                'classes': [],
                'class_names': [],
                'count': 0
            }

            for detection in yolo5_results['detections']:
                if detection['confidence'] >= conf_threshold:
                    bbox = detection['bbox']
                    box = np.array([bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']])

                    converted_results['boxes'].append(box)
                    converted_results['scores'].append(detection['confidence'])
                    converted_results['classes'].append(detection['class_id'])
                    converted_results['class_names'].append(detection['class_name'])

            converted_results['count'] = len(converted_results['boxes'])

            # Convert to numpy arrays
            if converted_results['count'] > 0:
                converted_results['boxes'] = np.array(converted_results['boxes'])
                converted_results['scores'] = np.array(converted_results['scores'])
                converted_results['classes'] = np.array(converted_results['classes'])

            return converted_results

        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration."""
        logger = logging.getLogger(self.__class__.__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    def _validate_model_classes(self) -> None:
        """Validate that model has expected classes."""
        available_classes = set(self.class_names.values())
        self.logger.info(f"Available classes: {available_classes}")

        # Check for wrap bread class (case insensitive)
        wrap_found = any("pie" in cls.lower()
                         for cls in available_classes)

        if not wrap_found:
            self.logger.warning("No wrap/bread class found. Please verify model classes.")

    def set_trigger_type(self, trigger_type: TriggerType) -> None:
        """Set trigger type with validation."""
        if not isinstance(trigger_type, TriggerType):
            raise ValueError("Invalid trigger type")
        self.trigger_type = trigger_type
        self.logger.info(f"Trigger type set to: {trigger_type.name}")

    def _validate_image(self, image: np.ndarray) -> None:
        """Validate input image."""
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a numpy array")

        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("Image must have shape (H, W, 3)")

        if image.size == 0:
            raise ValueError("Image is empty")

    def _is_wrap_in_tray(self,
                         wrap_box: Tuple[int, int, int, int],
                         tray_box: Tuple[int, int, int, int]) -> bool:
        """
        Check if wrap bread is properly positioned in tray.

        Args:
            wrap_box: Wrap coordinates (x0, y0, x1, y1)
            tray_box: Tray coordinates (tx0, ty0, tx1, ty1)

        Returns:
            True if wrap is positioned in tray
        """
        try:
            # Ensure coordinates are scalar values
            x0, y0, x1, y1 = [int(coord) for coord in wrap_box]
            tx0, ty0, tx1, ty1 = [int(coord) for coord in tray_box]

            # Check if wrap center is within tray bounds
            wrap_center_x = (x0 + x1) / 2
            wrap_center_y = (y0 + y1) / 2

            return (tx0 <= wrap_center_x <= tx1) and (ty0 <= wrap_center_y <= ty1)

        except Exception as e:
            self.logger.warning(f"Tray position check failed: {e}")
            return False

    def _is_in_counting_zone(self,
                             box: Tuple[int, int, int, int],
                             start_point: float,
                             end_point: float) -> bool:
        """
        Check if wrap is in the VERTICAL counting zone.
        For vertical movement, we check Y coordinates.

        Args:
            box: Wrap coordinates (x0, y0, x1, y1)
            start_point: Zone start boundary (Y coordinate)
            end_point: Zone end boundary (Y coordinate)

        Returns:
            True if wrap is in counting zone
        """
        try:
            # For vertical movement, check Y coordinates
            _, y0, _, y1 = [int(coord) for coord in box]
            return float(start_point) <= float(y0) and float(y1) <= float(end_point)
        except Exception as e:
            self.logger.warning(f"Counting zone check failed: {e}")
            return False

    def _generate_safe_filename(self, count: int, base_folder: str) -> str:
        """Generate safe filename for screenshots."""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"{count}_pies_{timestamp}.jpg"

        # Sanitize and validate path
        safe_folder = Path(base_folder).resolve()
        safe_path = safe_folder / filename

        # Ensure we're not writing outside the intended directory
        try:
            safe_path.relative_to(safe_folder)
        except ValueError:
            raise ValueError("Invalid file path detected")

        return str(safe_path)

    @contextmanager
    def _safe_video_capture(self, video_path: str):
        """Context manager for safe video capture."""
        cap = None
        try:
            video_file = Path(video_path)
            if not video_file.exists():
                raise FileNotFoundError(f"Video file not found: {video_path}")

            cap = cv2.VideoCapture(str(video_file))
            if not cap.isOpened():
                raise ValueError(f"Cannot open video file: {video_path}")

            yield cap
        finally:
            if cap is not None:
                cap.release()

    def _annotate_detection(self,
                            image: np.ndarray,
                            detection: WrapDetectionResult,
                            class_name: str) -> None:
        """
        Annotate single detection on image.

        Args:
            image: Image to annotate (modified in-place)
            detection: Detection result
            class_name: Class name for the detection
        """
        if not self.annotate:
            return

        x0, y0, x1, y1 = detection.coordinates

        # Determine color based on counting zone
        if class_name.lower() == "tray":
            color = Colors.BLUE
        elif detection.is_in_counting_zone:
            color = Colors.GREEN
        else:
            color = Colors.ORANGE

        # Draw bounding box
        cv2.rectangle(image, (x0, y0), (x1, y1), color, self.config.line_thickness)

        # Add label
        if not self.hide_labels:
            label = class_name if self.hide_conf else f'{class_name} {detection.confidence:.2f}'
            self._draw_label(image, (x0, y0), label, color)

        # Add zone indicator for wrap bread
        if "pie" in class_name.lower():
            zone_text = "IN ZONE" if detection.is_in_counting_zone else "OUT ZONE"
            cv2.putText(image, zone_text, (x0 + 5, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    def _draw_label(self,
                    image: np.ndarray,
                    position: Tuple[int, int],
                    text: str,
                    color: Tuple[int, int, int]) -> None:
        """Draw label with background."""
        x, y = position
        label_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]

        # Background rectangle
        cv2.rectangle(image,
                      (x, y - label_size[1] - 10),
                      (x + label_size[0], y),
                      color, -1)

        # Text
        cv2.putText(image, text, (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, Colors.WHITE, 2)

    def count_wraps(self,
                    image: np.ndarray,
                    conf_threshold: float = 0.50,
                    hardware_trigger: bool = False,
                    take_screenshot: bool = False,
                    screenshot_folder: str = "wrap_screenshots") -> Tuple[
        Dict[str, List], bool, CountResult, Optional[str]]:
        """
        Count wrap breads in image (VERTICAL movement).

        Args:
            image: Input image
            conf_threshold: Confidence threshold for detection
            hardware_trigger: Hardware trigger signal
            take_screenshot: Whether to save screenshot
            screenshot_folder: Screenshot save folder

        Returns:
            Tuple of (detections, trigger_fired, counts, screenshot_path)
        """
        # Validate inputs
        self._validate_image(image)

        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0")

        # Initialize results
        detections = {"pie": [], "Tray": []}
        counts = CountResult(0, 0, 0)
        new_count = False
        screenshot_path = None

        try:
            # Calculate VERTICAL counting zone boundaries
            height, width = image.shape[:2]
            start_point = self.config.roi_weight * height  # Y coordinate for top boundary
            end_point = (1 - self.config.roi_weight) * height  # Y coordinate for bottom boundary
            count_point = self.config.count_point_multiplier * start_point  # Top trigger zone

            # Run YOLO prediction
            start_time = time.time()
            results = self._predict(image, conf_threshold)
            prediction_time = (time.time() - start_time) * 1000

            if results['count'] == 0:
                self.look_for_wraps = True
                return detections, False, counts, None

            # Create working copy for annotation
            annotated_image = image.copy() if self.annotate else None

            # Find tray first
            tray_box = self._find_tray(results, detections)

            if tray_box is not None:
                # Process wrap breads with VERTICAL logic
                wrap_results = self._process_wrap_breads(
                    results, tray_box, start_point, end_point, count_point
                )

                detections["pie"] = wrap_results["detections"]
                counts = wrap_results["counts"]
                new_count = wrap_results["new_count"]

                # Annotate detections
                if self.annotate and annotated_image is not None:
                    self._annotate_all_detections(annotated_image, results, detections)

                    # Add HORIZONTAL counting zone visualization (for vertical movement)
                    self._draw_counting_zones(annotated_image, start_point, end_point)

            # Handle triggers and screenshots
            if annotated_image is not None:
                image_to_use = annotated_image
            else:
                image_to_use = image

            trigger_fired = self._handle_triggers(
                new_count, hardware_trigger, take_screenshot,
                image_to_use, int(counts.total), screenshot_folder
            )

            if trigger_fired and take_screenshot:
                screenshot_path = self._save_screenshot(
                    image_to_use, int(counts.total), screenshot_folder
                )

            # Display if enabled
            """if self.view_img and annotated_image is not None:
                cv2.imshow("Wrap Bread Counter", annotated_image)
                cv2.waitKey(1)"""

            # Update state
            if not detections["pie"]:
                self.look_for_wraps = True

            self.logger.debug(f"Counting completed in {prediction_time:.1f}ms - Found {counts.total} wraps")

            return detections, trigger_fired, counts, screenshot_path

        except Exception as e:
            self.logger.error(f"Counting failed: {e}")
            raise

    def _find_tray(self, results: Dict, detections: Dict) -> Optional[Tuple[int, int, int, int]]:
        """Find tray in detection results."""
        for i in range(results['count']):
            class_name = results['class_names'][i].lower()
            if "tray" in class_name:
                # Convert to scalar integers
                if isinstance(results['boxes'][i], np.ndarray):
                    box_array = results['boxes'][i].astype(int)
                    box = tuple(int(coord) for coord in box_array)
                else:
                    box = tuple(int(coord) for coord in results['boxes'][i])
                confidence = float(results['scores'][i])
                detections["Tray"].append([box, round(confidence, 2), True, None])
                return box
        return None

    def _process_wrap_breads(self,
                             results: Dict,
                             tray_box: Tuple[int, int, int, int],
                             start_point: float,
                             end_point: float,
                             count_point: float) -> Dict:
        """Process all wrap bread detections with VERTICAL movement logic."""
        detections = []
        total_count = 0
        in_zone_count = 0
        out_zone_count = 0
        one_out = False

        for i in range(results['count']):
            class_name = results['class_names'][i].lower()

            # possibility to skip unwanted classes
            # Check if this is a wrap bread (flexible class name matching)
            if not ("pie" in class_name):
                continue

            # Convert coordinates to integers to avoid numpy array issues
            if isinstance(results['boxes'][i], np.ndarray):
                box_array = results['boxes'][i].astype(int)
                box = tuple(int(coord) for coord in box_array)
            else:
                box = tuple(int(coord) for coord in results['boxes'][i])
            confidence = float(results['scores'][i])

            # Check if wrap is in tray (optional validation)
            if tray_box and not self._is_wrap_in_tray(box, tray_box):
                continue

            x0, y0, x1, y1 = box

            # Check if in VERTICAL counting zone
            in_counting_zone = self._is_in_counting_zone(box, start_point, end_point)

            # pixels → mm (simple average of width & height)
            w = x1 - x0
            h = y1 - y0
            diameter_px = (w + h) / 2
            size_mm = diameter_px * self.MM_PER_PIXEL

            # decide if the size is OK (for green) or bad (for red)  ← NEW
            size_ok = (self.MIN_SIZE_MM <= size_mm <= self.MAX_SIZE_MM)  # ← NEW

            # Create detection result
            detection = WrapDetectionResult(box, round(confidence, 2), in_counting_zone)
            detections.append([box, detection.confidence, size_ok, size_mm])  # ← NEW (size_ok replaces old flag)

            # Update counts
            total_count = int(total_count + 1)
            if in_counting_zone:
                in_zone_count = int(in_zone_count + 1)
            else:
                out_zone_count = int(out_zone_count + 1)

            # Check if wrap is out of counting region - VERTICAL logic
            try:
                # For vertical movement: check Y coordinates
                is_out = (float(start_point) > float(y0)) or (float(y1) > float(end_point)) or (
                        float(y1) < float(count_point))
                one_out = one_out or is_out
            except Exception as e:
                self.logger.warning(f"Out-of-zone check failed for box {box}: {e}")
                one_out = True

        # Determine if new count should trigger
        new_count = not one_out and self.look_for_wraps and total_count > 0
        if new_count:
            self.look_for_wraps = False

        return {
            "detections": detections,
            "counts": CountResult(int(total_count), int(in_zone_count), int(out_zone_count)),
            "new_count": new_count
        }

    def _draw_counting_zones(self, image: np.ndarray, start_point: float, end_point: float) -> None:
        """Draw HORIZONTAL counting zone boundaries for VERTICAL movement."""
        height, width = image.shape[:2]

        # Draw HORIZONTAL zone boundaries (for vertical movement)
        cv2.line(image, (0, int(start_point)), (width, int(start_point)), Colors.GREEN, 2)
        cv2.line(image, (0, int(end_point)), (width, int(end_point)), Colors.GREEN, 2)

        # Add zone labels
        cv2.putText(image, "COUNTING ZONE", (10, int(start_point) + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, Colors.GREEN, 2)

    def _annotate_all_detections(self, image: np.ndarray, results: Dict, detections: Dict) -> None:
        """Annotate all detections on image."""
        for i in range(results['count']):
            class_name = results['class_names'][i]
            if isinstance(results['boxes'][i], np.ndarray):
                box_array = results['boxes'][i].astype(int)
                box = tuple(int(coord) for coord in box_array)
            else:
                box = tuple(int(coord) for coord in results['boxes'][i])
            confidence = float(results['scores'][i])

            # Find corresponding detection for zone info
            in_zone = False

            if "pie" in class_name.lower():
                for det in detections["pie"]:
                    if det[0] == box:
                        in_zone = det[2]
                        break

            detection = WrapDetectionResult(box, confidence, in_zone)
            self._annotate_detection(image, detection, class_name)

    def _handle_triggers(self,
                         new_count: bool,
                         hardware_trigger: bool,
                         take_screenshot: bool,
                         image: np.ndarray,
                         wrap_count: int,
                         screenshot_folder: str) -> bool:
        """Handle trigger logic."""
        camera_triggered = new_count and (self.trigger_type == TriggerType.CAMERA)
        sensor_triggered = hardware_trigger and (self.trigger_type == TriggerType.SENSOR)
        return camera_triggered or sensor_triggered

    def _save_screenshot(self,
                         image: np.ndarray,
                         count: int,
                         folder: str) -> Optional[str]:
        """Save screenshot safely."""
        try:
            # Ensure folder exists
            folder_path = Path(folder)
            folder_path.mkdir(parents=True, exist_ok=True)

            # Generate safe filename
            screenshot_path = self._generate_safe_filename(count, folder)

            # Save image
            success = cv2.imwrite(screenshot_path, image)
            if success:
                self.logger.info(f"Screenshot saved: {screenshot_path}")
                return screenshot_path
            else:
                self.logger.error("Failed to save screenshot")
                return None

        except Exception as e:
            self.logger.error(f"Screenshot save failed: {e}")
            return None

    def _scale_and_annotate_detections(self,
                                       original_frame: np.ndarray,
                                       detections: Dict,
                                       scale_x: float,
                                       scale_y: float,
                                       counts: CountResult) -> np.ndarray:
        """Scale detection bounding boxes back to original frame size and annotate."""
        annotated_frame = original_frame.copy()

        # Draw HORIZONTAL counting zones on original frame (for vertical movement)
        if self.annotate:
            height, width = original_frame.shape[:2]
            start_point = self.config.roi_weight * height  # Y coordinate
            end_point = (1 - self.config.roi_weight) * height  # Y coordinate

            # Draw HORIZONTAL zone boundaries
            cv2.line(annotated_frame, (0, int(start_point)), (width, int(start_point)), Colors.GREEN, 2)
            cv2.line(annotated_frame, (0, int(end_point)), (width, int(end_point)), Colors.GREEN, 2)
            cv2.putText(annotated_frame, "COUNTING ZONE", (10, int(start_point) + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, Colors.GREEN, 2)

        # Annotate wrap bread detections
        for detection in detections.get("pie", []):
            box, confidence, in_zone, _ = detection

            # Ensure coordinates are scalar integers
            x0, y0, x1, y1 = [int(coord) for coord in box]

            # Scale coordinates back to original frame
            scaled_x0 = int(x0 * scale_x)
            scaled_y0 = int(y0 * scale_y)
            scaled_x1 = int(x1 * scale_x)
            scaled_y1 = int(y1 * scale_y)

            # Determine color
            color = Colors.GREEN if in_zone else Colors.ORANGE

            # Draw bounding box
            cv2.rectangle(annotated_frame, (scaled_x0, scaled_y0), (scaled_x1, scaled_y1),
                          color, self.config.line_thickness)

            # Add label
            if not self.hide_labels:
                label = "wrap" if self.hide_conf else f'wrap {confidence:.2f}'
                self._draw_label(annotated_frame, (scaled_x0, scaled_y0), label, color)

                # Zone indicator
                zone_text = "IN ZONE" if in_zone else "OUT ZONE"
                cv2.putText(annotated_frame, zone_text, (scaled_x0 + 5, scaled_y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # Annotate tray detections
        for detection in detections.get("Tray", []):
            box, confidence, _, _ = detection

            # Ensure coordinates are scalar integers
            x0, y0, x1, y1 = [int(coord) for coord in box]

            # Scale coordinates
            scaled_x0 = int(x0 * scale_x)
            scaled_y0 = int(y0 * scale_y)
            scaled_x1 = int(x1 * scale_x)
            scaled_y1 = int(y1 * scale_y)

            # Draw tray box
            color = Colors.BLUE
            cv2.rectangle(annotated_frame, (scaled_x0, scaled_y0), (scaled_x1, scaled_y1),
                          color, self.config.line_thickness)

            if not self.hide_labels:
                label = "Tray" if self.hide_conf else f'Tray {confidence:.2f}'
                self._draw_label(annotated_frame, (scaled_x0, scaled_y0), label, color)

        return annotated_frame

    def video_test(self,
                   video_path: str,
                   conf_threshold: float = 0.50,
                   window_scale: float = 0.7,
                   save_screenshots: bool = False,
                   screenshot_folder: str = "wrap_screenshots",
                   fps_limit: Optional[int] = None,
                   resize_input: Optional[Tuple[int, int]] = None) -> None:
        """
        Test wrap counting on video with performance metrics and resizing support.

        Args:
            video_path: Path to video file
            conf_threshold: Detection confidence threshold
            window_scale: Display window scale
            save_screenshots: Whether to save triggered screenshots
            screenshot_folder: Screenshot save folder
            fps_limit: Limit display FPS
            resize_input: Resize input frames to (width, height) before processing
        """
        self.logger.info(f"Starting wrap bread video test: {video_path}")

        try:
            with self._safe_video_capture(video_path) as cap:
                # Get video properties
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                if resize_input:
                    self.logger.info(
                        f"Video: {width}x{height} -> Processing: {resize_input[0]}x{resize_input[1]}, {fps:.1f}fps, {total_frames} frames")
                else:
                    self.logger.info(f"Video: {width}x{height}, {fps:.1f}fps, {total_frames} frames")

                # FPS control
                if fps_limit:
                    delay = int(1000 / fps_limit)
                else:
                    delay = int(1000 / fps) if fps > 0 else 33

                frame_count = 0
                paused = False
                frame_times = []

                print("Controls: 'q' to quit, 'p' to pause/resume, 's' to save frame")
                print("VERTICAL movement detection - Horizontal green lines show counting zone")
                print(f"Using {self.model_type.name} model")

                while True:
                    if not paused:
                        ret, frame = cap.read()
                        if not ret:
                            self.logger.info("End of video")
                            break

                        frame_count += 1
                        frame_start = time.time()

                        # Initialize variables in case of error
                        original_frame = frame.copy()
                        processing_frame = frame.copy()
                        scale_x, scale_y = 1.0, 1.0

                        if resize_input is not None:
                            # Calculate scale factors
                            orig_h, orig_w = original_frame.shape[:2]
                            new_w, new_h = resize_input
                            scale_x = orig_w / new_w
                            scale_y = orig_h / new_h

                            # Resize frame for processing
                            processing_frame = cv2.resize(frame, resize_input)

                        try:
                            # Run counting on processing frame
                            detections, trigger, counts, screenshot_path = self.count_wraps(
                                processing_frame,
                                conf_threshold=conf_threshold,
                                take_screenshot=False,  # We'll save the original size frame
                                screenshot_folder=screenshot_folder
                            )

                            # Scale bounding boxes back to original frame and annotate
                            if resize_input is not None:
                                original_frame = self._scale_and_annotate_detections(
                                    original_frame, detections, scale_x, scale_y, counts
                                )
                            else:
                                original_frame = self._scale_and_annotate_detections(
                                    original_frame, detections, 1, 1, counts
                                )

                            # Save screenshot of original size frame if triggered
                            if trigger and save_screenshots:
                                screenshot_path = self._save_screenshot(
                                    original_frame, int(counts.total), screenshot_folder
                                )

                            # Calculate performance metrics
                            frame_time = time.time() - frame_start
                            frame_times.append(frame_time)
                            if len(frame_times) > 30:
                                frame_times.pop(0)

                            avg_frame_time = sum(frame_times) / len(frame_times)
                            real_fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0

                            # Create display frame
                            display_frame = self._create_display_frame(
                                original_frame, frame_count, total_frames, counts, trigger
                            )

                            # Add performance info
                            perf_text = f"Real FPS: {real_fps:.1f} | Pred: {frame_time * 1000:.1f}ms"
                            cv2.putText(display_frame, perf_text, (10, 120),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, Colors.WHITE, 2)

                            # Scale for display
                            if window_scale != 1.0:
                                h, w = display_frame.shape[:2]
                                new_width = int(w * window_scale)
                                new_height = int(h * window_scale)
                                display_frame = cv2.resize(display_frame, (new_width, new_height))

                        except Exception as e:
                            self.logger.error(f"Frame {frame_count} processing failed: {e}")
                            display_frame = original_frame

                    # Display frame
                    #cv2.imshow(f"Wrap Bread Counter - Vertical Movement ({self.model_type.name})", display_frame)

                    # Handle keyboard input
                    key = cv2.waitKey(delay) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('p'):
                        paused = not paused
                        self.logger.info(f"{'Paused' if paused else 'Resumed'}")
                    elif key == ord('s') and not paused:
                        save_path = f"manual_wrap_frame_{frame_count:06d}.jpg"
                        cv2.imwrite(save_path, frame)
                        self.logger.info(f"Manual save: {save_path}")

        except Exception as e:
            self.logger.error(f"Video test failed: {e}")
            raise
        finally:
            cv2.destroyAllWindows()
            self.logger.info("Video test completed")

    def _create_display_frame(self,
                              frame: np.ndarray,
                              frame_count: int,
                              total_frames: int,
                              counts: CountResult,
                              trigger: bool) -> np.ndarray:
        """Create frame with overlay information."""
        display_frame = frame.copy()

        # Frame and count info
        info_text = f"Frame: {frame_count}/{total_frames} | Total Wraps: {counts.total}"
        cv2.putText(display_frame, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, Colors.WHITE, 2)

        # Zone distribution
        zone_text = f"In Zone: {counts.in_zone} | Out Zone: {counts.out_zone}"
        cv2.putText(display_frame, zone_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, Colors.WHITE, 2)

        # Movement type and model indicator
        movement_text = f"VERTICAL MOVEMENT ({self.model_type.name})"
        cv2.putText(display_frame, movement_text, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, Colors.GREEN, 2)

        # Trigger indicator
        if trigger:
            cv2.putText(display_frame, "COUNT TRIGGER!", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, Colors.RED, 3)

        return display_frame

    def get_model_info(self) -> Dict:
        """Get comprehensive model information."""
        try:
            if self.model_type == ModelType.YOLOV11:
                base_info = self.predictor.get_model_info()
            else:
                base_info = self.predictor.get_model_info()

            return {
                **base_info,
                "detector_type": "Wrap Bread Counter - Vertical Movement",
                "model_type": self.model_type.name,
                "trigger_type": self.trigger_type.name,
                "movement_direction": "vertical",
                "counting_zones": "horizontal_lines",
                "config": {
                    "iou_threshold": self.config.iou_threshold,
                    "max_detections": self.config.max_detections,
                    "roi_weight": self.config.roi_weight
                }
            }
        except Exception as e:
            self.logger.error(f"Failed to get model info: {e}")
            return {"error": str(e)}


# Example usage
if __name__ == "__main__":
    try:
        # Model paths
        yolo11_weights = r"C:\Users\youss\Documents\test\best_scratch.pt"  # YOLOv11 model
        yolo5_weights = r"C:\Users\youss\Documents\test\best_last.pt"  # YOLOv5 model
        test_video = r"C:\Users\youss\Documents\test\reference_rotated_ccw.mov"

        # Configuration for vertical wrap counting
        config = CountingConfig(
            iou_threshold=0.26,
            max_detections=500,
            line_thickness=2,
            roi_weight=0.02  # 2% margin from edges
        )

        # Initialize wrap counter for VERTICAL movement with YOLOv11
        # print("Testing YOLOv11 model...")
        # counter_v11 = WrapBreadCounter(
        #     weights_path=yolo11_weights,
        #     model_type=ModelType.YOLOV11,
        #     config=config,
        #     device="auto",
        #     debug=True
        # )

        # Test on video with vertical movement
        # counter_v11.video_test(
        #     video_path=test_video,
        #     conf_threshold=0.30,
        #     window_scale=0.6,
        #     save_screenshots=True,
        #     screenshot_folder="vertical_wrap_captures_v11",
        #     fps_limit=30,
        #     resize_input=(int(1920 / 2.5), int(1080 / 2.5))
        # )

        # Now test with YOLOv5
        print("\nTesting YOLOv5 model...")
        counter_v5 = WrapBreadCounter(
            weights_path=yolo5_weights,
            model_type=ModelType.YOLOV5,
            config=config,
            device="auto",
            debug=True
        )

        # Test on video with YOLOv5
        counter_v5.video_test(
            video_path=test_video,
            conf_threshold=0.9,
            window_scale=0.5,
            save_screenshots=True,
            screenshot_folder="vertical_wrap_captures_v5",
            fps_limit=30
        )

        print("Vertical wrap counting system ready!")
        print("- Horizontal green lines show counting zones")
        print("- Wraps move top-to-bottom or bottom-to-top")
        print("- Counting based on Y coordinates")
        print("- Supports both YOLOv5 and YOLOv11 models")

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()