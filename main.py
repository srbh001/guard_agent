import time
import cv2
from guard_audio import GuardAudio
from face_guard import FaceGuard
from sprint import sprint


class GuardAgent:
    def __init__(self, camera_index: int = 0):
        known = {
            "Saurabh": "saurabh.jpg",
            "Cherish": "cherish.jpg",
        }
        self.face_guard = FaceGuard(known_faces=known, threshold=0.4)
        self.guard_agent = GuardAudio(model_size="tiny")
        self.camera_index = camera_index

    def verify_and_activate(
        self, duration: float = 1.0, min_fraction: float = 0.5, mirror: bool = False
    ):
        """
        Verify identity by sampling the camera for `duration` seconds.
        A trusted person must appear in at least `min_fraction` of sampled frames
        to consider verification successful.
        """
        cam_idx = getattr(self.face_guard, "camera_index", self.camera_index)
        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            sprint(f"Cannot open camera index {cam_idx}", type="e")
            return

        start_ts = time.time()
        frames = 0
        name_counts = {}
        max_confidence_for_name = {}

        sprint(f"Starting verification sampling for {duration} seconds...")

        try:
            while (time.time() - start_ts) < duration:
                ret, frame = cap.read()
                if not ret:
                    sprint("Failed to grab frame from camera.", type="w")
                    time.sleep(0.05)
                    continue

                if mirror:
                    frame = cv2.flip(frame, 1)

                detections = self.face_guard.who_is_there(frame)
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

                # tiny sleep to be gentle on CPU
                time.sleep(0.01)
        finally:
            cap.release()

        if frames == 0:
            sprint("No frames captured during verification.", type="e")
            return

        if not name_counts:
            sprint("No trusted face detected during verification.", type="e")
            return

        # determine most-seen trusted name and its stats
        best_name, count = max(name_counts.items(), key=lambda kv: kv[1])
        fraction = count / frames
        best_conf = max_confidence_for_name.get(best_name, 0.0)

        sprint(
            f"Verification summary: '{best_name}' seen in {count}/{frames} frames "
            f"({fraction:.2f} fraction), best confidence {best_conf:.2f}"
        )

        if fraction >= min_fraction:
            sprint(
                f"Trusted person '{best_name}' verified (threshold {min_fraction}). Activating guard mode."
            )
            try:
                setattr(self.guard_agent, "speaker", best_name)
            except Exception:
                pass
            self.guard_agent.activate_guard_mode()
        else:
            sprint(
                f"Trusted person not consistently present (seen {fraction:.2f}, required {min_fraction}).",
                type="e",
            )

    def run(self):
        while True:
            command = self.guard_agent.record_and_transcribe(duration=5)

            if "guard" in command and "room" in command:
                self.verify_and_activate(duration=1.0, min_fraction=0.5, mirror=False)
            elif "stop" in command or "deactivate" in command:
                self.guard_agent.deactivate_guard_mode()
            elif "exit" in command or "quit" in command:
                self.guard_agent.respond("Goodbye! Exiting.")
                break


if __name__ == "__main__":
    system = GuardAgent()
    system.run()
