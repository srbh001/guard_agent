import cv2
import face_recognition
import numpy as np
from typing import List, Dict
from sprint import sprint


class FaceGuard:
    def __init__(self, known_faces: dict, threshold=0.4):
        """
        known_faces: dict of {name: image_path}
        Example: {"Saurabh": "saurabh.jpg", "Alice": "alice.jpg"}
        """
        self.threshold = 0.4  # distance threshold for face recognition
        self.known_face_encodings = []
        self.known_face_names = []

        for name, img_path in known_faces.items():
            img = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(img)
            if encodings:
                self.known_face_encodings.append(encodings[0])
                self.known_face_names.append(name)
                sprint(f"Enrolled {name}")
            else:
                sprint(f"No face found in {img_path}", "w")

    def who_is_there(self, frame: np.ndarray) -> List[dict]:
        """
        Analyze a single BGR frame (already oriented how you want to draw it).
        Returns a list of dictionaries like:
        {
          "name": str,
          "confidence": float,   # 0.0..1.0 (calculated as 1 - distance)
          "box": (top, right, bottom, left),
          "is_intruder": bool,
          "distance": float or None
        }
        """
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
                confidence = max(0.0, 1.0 - best_dist)  # simple similarity estimate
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

    def visualize(self, mirror=False):
        """
        Open webcam feed and visualize detections with bounding boxes.
        Press 'q' to quit.
        """
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()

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

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    known = {"Saurabh": "saurabh.jpg", "Cherish": "cherish.jpg"}

    fg = FaceGuard(known_faces=known)

    fg.visualize(mirror=True)
