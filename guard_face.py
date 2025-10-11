import cv2
import face_recognition
import numpy as np
import os
import time
import threading
from sprint import sprint


class FaceGuard:
    def __init__(
        self,
        known_faces: dict,
        threshold=0.4,
        camera_index=0,
        intruder_folder="intruder",
    ):
        """
        Enhanced FaceGuard initialization with better error handling.

        Args:
            known_faces: dict of {name: image_path}
            threshold: distance threshold for face recognition
            camera_index: camera device index
            intruder_folder: folder to save intruder faces
        """
        self.threshold = threshold
        self.camera_index = camera_index
        self.intruder_folder = intruder_folder
        self.known_face_encodings = []
        self.known_face_names = []
        self.is_monitoring = False
        self.monitor_thread = None
        self.cap = None
        self.on_intruder_detected = None
        
        # Track intruder encodings to avoid duplicate saves
        self.intruder_encodings = []
        self.intruder_last_seen = {}  # encoding_idx -> timestamp
        
        # Thread safety
        self._cleanup_in_progress = False
        self._camera_lock = threading.Lock()

        os.makedirs(self.intruder_folder, exist_ok=True)
        
        self._initialize_camera()

        self._load_known_faces(known_faces)

        sprint(
            f"FaceGuard initialized with {len(self.known_face_names)} "
            f"known faces, camera index {camera_index}"
        )

    def _initialize_camera(self):
        """Initialize camera with error handling."""
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            sprint(f"Failed to open camera index {self.camera_index}", type="e")
            raise RuntimeError(f"Cannot access camera {self.camera_index}")

        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        sprint(f"Camera {self.camera_index} initialized successfully")

    def _load_known_faces(self, known_faces: dict):
        """Load known faces with enhanced error handling."""
        loaded_count = 0
        for name, img_path in known_faces.items():
            try:
                if not os.path.exists(img_path):
                    sprint(f"Image file not found: {img_path}", type="w")
                    continue

                img = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(img)

                if encodings:
                    self.known_face_encodings.append(encodings[0])
                    self.known_face_names.append(name)
                    sprint(f" Enrolled {name} from {img_path}")
                    loaded_count += 1
                else:
                    sprint(f"No face found in {img_path}", type="w")

            except Exception as e:
                sprint(f"Error loading {img_path}: {str(e)}", type="e")

        if loaded_count == 0:
            sprint(
                "No known faces loaded!",
                type="w",
            )

    def who_is_there(self, frame: np.ndarray) -> list:
        """
        Analyze a single BGR frame and detect faces.
        Returns list of detection dictionaries with name, confidence, etc.
        """
        if self._cleanup_in_progress:
            return []
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        detections = []
        for loc, enc in zip(locations, encodings):
            if self.known_face_encodings:
                distances = face_recognition.face_distance(
                    self.known_face_encodings, enc
                )
                best_idx = int(np.argmin(distances))
                best_dist = float(distances[best_idx])
                confidence = max(0.0, 1.0 - best_dist)
                is_intruder = confidence < self.threshold
                name = "Intruder" if is_intruder else self.known_face_names[best_idx]
            else:
                best_dist = None
                confidence = 0.0
                is_intruder = True
                name = "Intruder"

            detections.append(
                {
                    "name": name,
                    "confidence": confidence,
                    "box": loc,  # (top, right, bottom, left)
                    "is_intruder": is_intruder,
                    "distance": best_dist,
                }
            )

        return detections

    def verify_and_activate(
        self, duration: float = 1.0, min_fraction: float = 0.5, mirror: bool = False
    ) -> tuple:
        """
        Verify identity by sampling camera for duration seconds.
        Returns (success: bool, best_name: str or None)
        """
        if self._cleanup_in_progress:
            return False, None
        
        start_ts = time.time()
        frames = 0
        name_counts = {}
        max_confidence_for_name = {}

        sprint(f"Starting verification sampling for {duration} seconds...")

        try:
            while (time.time() - start_ts) < duration:
                if self._cleanup_in_progress:
                    break
                
                with self._camera_lock:
                    if not self.cap or not self.cap.isOpened():
                        break
                    ret, frame = self.cap.read()
                
                if not ret:
                    sprint("Failed to grab frame from camera.", type="w")
                    time.sleep(0.05)
                    continue

                if mirror:
                    frame = cv2.flip(frame, 1)

                detections = self.who_is_there(frame)
                frames += 1

                if not detections:
                    continue

                best = max(detections, key=lambda d: d.get("confidence", 0.0))
                if not best.get("is_intruder", True):
                    name = best["name"]
                    conf = best.get("confidence", 0.0)
                    name_counts[name] = name_counts.get(name, 0) + 1
                    max_confidence_for_name[name] = max(
                        max_confidence_for_name.get(name, 0.0), conf
                    )

                time.sleep(0.01)

        except Exception as e:
            sprint(f"Error during verification: {e}", type="e")
            return False, None

        if frames == 0:
            sprint("No frames captured during verification.", type="e")
            return False, None

        if not name_counts:
            sprint("No trusted face detected during verification.", type="e")
            return False, None

        # Determine most-seen trusted name and its stats
        best_name, count = max(name_counts.items(), key=lambda kv: kv[1])
        fraction = count / frames
        best_conf = max_confidence_for_name.get(best_name, 0.0)

        sprint(
            f"Verification: '{best_name}' in {count}/{frames} frames "
            f"({fraction:.2f}), confidence {best_conf:.2f}"
        )

        success = fraction >= min_fraction
        if success:
            sprint(f"Trusted person '{best_name}' verified!")
        else:
            sprint(
                f"Verification failed (seen {fraction:.2f}, required {min_fraction})"
            )

        return success, best_name if success else None

    def save_intruder_face(self, frame: np.ndarray, detection: dict, encoding=None):
        """
        Crop and save an intruder's face with timestamp.
        Uses face encoding to avoid saving duplicates of the same person.
        Returns path to saved image or None if duplicate.
        """
        # If encoding not provided, compute it
        if encoding is None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            top, right, bottom, left = detection["box"]
            face_encodings = face_recognition.face_encodings(
                rgb, [(top, right, bottom, left)]
            )
            if not face_encodings:
                sprint("Could not compute encoding for intruder face", "w")
                return None
            encoding = face_encodings[0]

        # Check if this intruder has been seen before
        current_time = time.time()
        cooldown = 30  # seconds between saves for same person

        is_duplicate = False
        if self.intruder_encodings:
            distances = face_recognition.face_distance(
                self.intruder_encodings, encoding
            )
            min_dist = float(np.min(distances))
            best_idx = int(np.argmin(distances))

            # If very similar face seen recently, skip
            if min_dist < 0.6:  # Same person threshold
                last_seen = self.intruder_last_seen.get(best_idx, 0)
                if current_time - last_seen < cooldown:
                    # sprint(
                    #     f"Skipping duplicate intruder save "
                    #     f"(seen {current_time - last_seen:.1f}s ago)",
                    #     "i",
                    # )
                    return None
                else:
                    # Update last seen time
                    self.intruder_last_seen[best_idx] = current_time
                    is_duplicate = True

        # Save the image
        timestamp = int(time.time())
        filename = f"intruder_{timestamp}_{detection['confidence']:.2f}.jpg"
        filepath = os.path.join(self.intruder_folder, filename)

        # Crop face from frame with padding
        top, right, bottom, left = detection["box"]
        padding = 20
        height, width = frame.shape[:2]
        top = max(0, top - padding)
        bottom = min(height, bottom + padding)
        left = max(0, left - padding)
        right = min(width, right + padding)

        face_crop = frame[top:bottom, left:right]
        cv2.imwrite(filepath, face_crop)
        sprint(f"Saved intruder face: {filename}")

        # Store encoding if new
        if not is_duplicate:
            self.intruder_encodings.append(encoding)
            self.intruder_last_seen[len(self.intruder_encodings) - 1] = current_time

        return filepath

    def start_continuous_monitoring(self, on_intruder_callback=None):
        """Start continuous camera monitoring in a separate thread."""
        if self.is_monitoring:
            sprint("Monitoring already running", type="w")
            return

        self.on_intruder_detected = on_intruder_callback
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(
            target=self._monitoring_loop, daemon=True
        )
        self.monitor_thread.start()
        sprint("Started continuous monitoring")

    def stop_continuous_monitoring(self):
        """Stop continuous camera monitoring."""
        if not self.is_monitoring:
            sprint("Monitoring not running", type="w")
            return

        self.is_monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
        sprint("Stopped continuous monitoring")

    def _monitoring_loop(self):
        """Internal monitoring loop that runs in separate thread."""
        while self.is_monitoring:
            try:
                if self._cleanup_in_progress:
                    break
                
                with self._camera_lock:
                    if not self.cap or not self.cap.isOpened():
                        sprint("Camera not available in monitoring loop", "w")
                        time.sleep(1)
                        continue
                    ret, frame = self.cap.read()
                
                if not ret:
                    time.sleep(0.1)
                    continue

                detections = self.who_is_there(frame)

                for detection in detections:
                    if detection["is_intruder"]:
                        # Compute encoding for duplicate detection
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        top, right, bottom, left = detection["box"]
                        face_encodings = face_recognition.face_encodings(
                            rgb, [(top, right, bottom, left)]
                        )

                        if face_encodings:
                            encoding = face_encodings[0]
                            # save_intruder_face handles duplicate detection
                            saved_path = self.save_intruder_face(
                                frame, detection, encoding
                            )

                            # Only call callback if actually saved (not dup)
                            if saved_path and self.on_intruder_detected:
                                self.on_intruder_detected(detection)

                time.sleep(0.1)  # Process ~10 FPS to reduce CPU usage

            except Exception as e:
                sprint(f"Error in monitoring loop: {e}", type="e")
                if not self.is_monitoring:
                    break
                time.sleep(1)

    def visualize(self, mirror=False):
        """
        Open webcam feed and visualize detections with bounding boxes.
        Press 'q' to quit.
        """
        while True:
            ret, frame = self.cap.read()

            if mirror:
                frame = cv2.flip(frame, 1)

            if not ret:
                sprint("Failed to grab frame", "e")
                break

            detections = self.who_is_there(frame)

            for det in detections:
                top, right, bottom, left = det["box"]
                color = (0, 0, 255) if det["is_intruder"] else (0, 255, 0)

                # Box
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

                # Label background + text
                label = f"{det['name']} ({det['confidence']:.2f})"
                cv2.rectangle(
                    frame, (left, bottom - 20), (right, bottom), color, cv2.FILLED
                )
                cv2.putText(
                    frame,
                    label,
                    (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )

            cv2.imshow("FaceGuard", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cv2.destroyAllWindows()

    def cleanup(self):
        """Clean up resources."""
        sprint("Starting FaceGuard cleanup...")
        self._cleanup_in_progress = True
        
        # Stop monitoring thread first
        self.stop_continuous_monitoring()
        
        # Give threads time to exit
        time.sleep(0.2)
        
        # Release camera safely with lock
        with self._camera_lock:
            if self.cap:
                try:
                    if self.cap.isOpened():
                        self.cap.release()
                    self.cap = None
                except Exception as e:
                    sprint(f"Error releasing camera: {e}", "w")
        
        # Destroy any OpenCV windows
        try:
            cv2.destroyAllWindows()
            # Give CV2 time to cleanup
            cv2.waitKey(1)
        except Exception as e:
            sprint(f"Error destroying windows: {e}", "w")
        
        sprint("FaceGuard cleaned up")


if __name__ == "__main__":
    known = {"Saurabh": "saurabh.jpg", "Cherish": "cherish.jpg"}
    fg = FaceGuard(known_faces=known)
    fg.visualize(mirror=True)
