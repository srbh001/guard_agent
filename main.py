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
        self.face_guard = FaceGuard(
            known_faces=known, threshold=0.4, camera_index=camera_index
        )
        self.guard_agent = GuardAudio(model_size="tiny")
        self.camera_index = camera_index


        def on_intruder_detected(detection):
            sprint(
                f"INTRUDER DETECTED: {detection['name']} "
                f"(confidence: {detection['confidence']:.2f})",
                "e"
            )
            if (
                hasattr(self.guard_agent, "state")
                and self.guard_agent.state == "GUARD_MODE"
            ):
                self.guard_agent.respond(
                    f"Intruder detected! Confidence {detection['confidence']:.2f}"
                )

        self.face_guard.on_intruder_detected = on_intruder_detected

    def run(self):
        # Start continuous monitoring immediately
        sprint("Starting continuous room monitoring...")
        self.face_guard.start_continuous_monitoring()

        try:
            while True:
                command = self.guard_agent.record_and_transcribe(duration=5)

                if "guard" in command and "room" in command:
                    success, verified_name = self.face_guard.verify_and_activate(
                        duration=1.0, min_fraction=0.5, mirror=False
                    )

                    if success:
                        sprint(
                            f"Trusted person '{verified_name}' verified. Activating guard mode."
                        )
                        try:
                            setattr(self.guard_agent, "speaker", verified_name)
                        except Exception:
                            pass
                        self.guard_agent.activate_guard_mode()
                    else:
                        # Check if any face was detected during verification
                        # If verification failed but faces were detected, it's an intruder
                        ret, frame = self.face_guard.cap.read()
                        if ret:
                            detections = self.face_guard.who_is_there(frame)
                            if detections:
                                sprint(
                                    "🚨 INTRUDER DETECTED during verification attempt!",
                                    type="e",
                                )
                                self.guard_agent.respond(
                                    "INTRUDER ALERT! Unauthorized person detected. Access denied!"
                                )

                                # Save intruder face(s) from verification attempt
                                for detection in detections:
                                    if detection["is_intruder"]:
                                        self.face_guard.save_intruder_face(
                                            frame, detection
                                        )
                                        sprint(
                                            f"Saved intruder face with confidence {detection['confidence']:.2f}"
                                        )
                            else:
                                sprint(
                                    "Verification failed - no face detected.", type="w"
                                )
                                self.guard_agent.respond(
                                    "No person detected. Please position yourself in front of the camera."
                                )
                        else:
                            sprint(
                                "Verification failed. Guard mode not activated.",
                                type="e",
                            )
                            self.guard_agent.respond(
                                "Verification failed. Access denied."
                            )

                elif "stop" in command or "deactivate" in command:
                    self.guard_agent.deactivate_guard_mode()
                elif "exit" in command or "quit" in command:
                    self.guard_agent.respond("Goodbye! Shutting down guard system.")
                    break

        finally:
            # Clean up resources
            sprint("Shutting down guard system...")
            self.face_guard.cleanup()


if __name__ == "__main__":
    system = GuardAgent()
    try:
        system.run()
    except KeyboardInterrupt:
        sprint("System interrupted by user")
        system.face_guard.cleanup()
