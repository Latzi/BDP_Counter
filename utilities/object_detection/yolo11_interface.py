import numpy as np
import cv2
from ultralytics import YOLO
import torch
import time
from typing import Optional, List, Dict, Tuple


class YOLOv11Predictor:
    """
    Fast YOLOv11 predictor for integration into projects.
    Supports custom weights and numpy array inputs.
    """

    def __init__(self, weight_path: str, device: str = 'auto', half: bool = True):
        """
        Initialize YOLOv11 predictor.

        Args:
            weight_path (str): Path to YOLO weights file (.pt)
            device (str): Device to run inference on ('cpu', 'cuda', 'auto')
            half (bool): Use half precision (FP16) for faster inference
        """
        self.weight_path = weight_path
        self.device = self._get_device(device)
        self.half = half and self.device != 'cpu'

        # Load model
        self.model = self._load_model()

        # Warm up model
        self._warmup()

    def _get_device(self, device: str) -> str:
        """Determine the best device for inference."""
        if device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return device

    def _load_model(self) -> YOLO:
        """Load and configure YOLO model."""
        model = YOLO(self.weight_path)
        model.to(self.device)

        if self.half:
            model.model.half()

        # Set model to evaluation mode
        model.model.eval()

        return model

    def _warmup(self, img_size: Tuple[int, int] = (640, 640)) -> None:
        """Warm up model with dummy input for faster first prediction."""
        dummy_img = np.random.randint(0, 255, (img_size[1], img_size[0], 3), dtype=np.uint8)
        _ = self.predict(dummy_img, verbose=False)

    def predict(
            self,
            image: np.ndarray,
            conf: float = 0.25,
            iou: float = 0.45,
            max_det: int = 300,
            classes: Optional[List[int]] = None,
            verbose: bool = True
    ) -> Dict:
        """
        Perform prediction on numpy image.

        Args:
            image (np.ndarray): Input image as numpy array (H, W, C) in BGR format
            conf (float): Confidence threshold
            iou (float): IoU threshold for NMS
            max_det (int): Maximum number of detections
            classes (List[int]): Filter by class indices
            verbose (bool): Print prediction info

        Returns:
            Dict: Prediction results with boxes, scores, classes, and class names
        """
        # Validate input
        if not isinstance(image, np.ndarray):
            raise ValueError("Image must be a numpy array")

        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("Image must have shape (H, W, 3)")

        # Run prediction
        results = self.model.predict(
            image,
            conf=conf,
            iou=iou,
            max_det=max_det,
            classes=classes,
            verbose=verbose,
            device=self.device,
            half=self.half
        )

        # Extract results
        return self._extract_results(results[0])

    def _extract_results(self, result) -> Dict:
        """Extract and format prediction results."""
        boxes = result.boxes

        if boxes is None:
            return {
                'boxes': np.array([]),
                'scores': np.array([]),
                'classes': np.array([]),
                'class_names': [],
                'count': 0
            }

        # Convert to numpy and CPU
        boxes_xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)

        # Get class names
        class_names = [self.model.names[cls] for cls in classes]

        return {
            'boxes': boxes_xyxy,  # (N, 4) - x1, y1, x2, y2
            'scores': scores,  # (N,) - confidence scores
            'classes': classes,  # (N,) - class indices
            'class_names': class_names,  # List of class names
            'count': len(boxes_xyxy)
        }

    def predict_batch(
            self,
            images: List[np.ndarray],
            conf: float = 0.25,
            iou: float = 0.45,
            max_det: int = 300,
            classes: Optional[List[int]] = None
    ) -> List[Dict]:
        """
        Perform batch prediction on multiple numpy images.

        Args:
            images (List[np.ndarray]): List of input images
            conf (float): Confidence threshold
            iou (float): IoU threshold for NMS
            max_det (int): Maximum number of detections
            classes (List[int]): Filter by class indices

        Returns:
            List[Dict]: List of prediction results
        """
        results = self.model.predict(
            images,
            conf=conf,
            iou=iou,
            max_det=max_det,
            classes=classes,
            verbose=False,
            device=self.device,
            half=self.half
        )

        return [self._extract_results(result) for result in results]

    def draw_results(
            self,
            image: np.ndarray,
            results: Dict,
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

        for i in range(results['count']):
            x1, y1, x2, y2 = results['boxes'][i].astype(int)
            score = results['scores'][i]
            class_name = results['class_names'][i]

            # Draw bounding box
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), thickness)

            # Draw label
            label = f"{class_name}: {score:.2f}"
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

    def get_model_info(self) -> Dict:
        """Get model information."""
        return {
            'device': self.device,
            'half_precision': self.half,
            'model_path': self.weight_path,
            'class_names': self.model.names,
            'num_classes': len(self.model.names)
        }

    def video_test(
            self,
            video_path: str,
            conf: float = 0.25,
            iou: float = 0.45,
            max_det: int = 300,
            classes: Optional[List[int]] = None,
            thickness: int = 2,
            font_scale: float = 0.5,
            window_name: str = "YOLOv11 Video Test",
            fps_limit: Optional[int] = None,
            window_scale: float = 1.0,
            resize_input: Optional[Tuple[int, int]] = None
    ) -> None:
        """
        Test YOLO model on video file and display results in real-time.

        Args:
            video_path (str): Path to input video file (.mp4, .avi, etc.)
            conf (float): Confidence threshold
            iou (float): IoU threshold for NMS
            max_det (int): Maximum number of detections
            classes (List[int]): Filter by class indices
            thickness (int): Box line thickness
            font_scale (float): Text font scale
            window_name (str): CV2 window name
            fps_limit (int): Limit FPS for display (None for original speed)
            window_scale (float): Scale factor for display window (1.0 = original size, 0.5 = half size)
            resize_input: Resize input frames to (width, height) before processing. None = no resize
        """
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
                    results = self.predict(
                        frame,
                        conf=conf,
                        iou=iou,
                        max_det=max_det,
                        classes=classes,
                        verbose=False
                    )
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
                    info_text = f"Frame: {frame_count}/{total_frames} | Objects: {results['count']}"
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
            print("Video test completed")


# Example usage
if __name__ == "__main__":
    # yolo 11 model
    weights = r"C:\Users\youss\Documents\test\best_scratch.pt"
    test_video = r"C:\Users\youss\Documents\test\reference.mov"

    # Initialize predictor
    predictor = YOLOv11Predictor(
        weight_path=weights,  # or path to your custom weights
        device="cuda",  # or "cpu", "cuda"
        half=False  # Use FP16 for faster inference
    )

    # Test on video
    predictor.video_test(
        video_path=test_video,
        conf=0.3,  # Detection confidence
        iou=0.45,  # NMS threshold
        fps_limit=30,  # Limit display FPS (optional)
        thickness=2,  # Box thickness
        font_scale=0.5,  # Text size
        window_scale=0.5
    )

    # Get model info
    info = predictor.get_model_info()
    print(f"Model info: {info}")

    # Test on video (replace with your video path)
    # predictor.video_test(
    #     video_path="your_video.mp4",
    #     conf=0.3,
    #     fps_limit=30  # Limit to 30 FPS for smoother display
    # )
