import time
import cv2
from guard_audio import GuardAudio
from guard_face import FaceGuard
from sprint import sprint
from llm import GenerativeRoomGuardAgent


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
        self.llm_agent = GenerativeRoomGuardAgent(agent_name="Guard-17")
        self.camera_index = camera_index
        self.state = "IDLE"

        def on_intruder_detected(detection):
            sprint(
                f"INTRUDER DETECTED: {detection['name']} "
                f"(confidence: {detection['confidence']:.2f})",
                "e",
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
        try:
            while True:
                command = self.guard_agent.record_and_transcribe(duration=5)
                ACTIVATE_COMMANDS = ["activate", "guard", "start", "monitor"]
                if self.state == "IDLE":
                    if (
                        any(ac in command for ac in ACTIVATE_COMMANDS)
                        and "room" in command
                    ):
                        sprint("Starting continuous room monitoring...")
                        self.face_guard.start_continuous_monitoring()

                        THRESHOLD = 5  # Tries 5 times to find the user or intruder if no face is found.
                        for i in range(THRESHOLD):
                            a = self.verify_set_state_loop()
                            if a:
                                break

                    elif "stop" in command or "deactivate" in command:
                        self.guard_agent.deactivate_guard_mode()
                    elif "exit" in command or "quit" in command:
                        self.guard_agent.respond("Goodbye! Shutting down guard system.")
                        break
                if self.state == "INTRUDER":
                    agent_response = self.llm_agent.respond(command)
                    sprint("AGENT says: " + agent_response, "w")
                    self.guard_agent.respond(agent_response)
                if self.state == "TRUSTED":
                    if "exit" in command:
                        sprint("Exiting guard mode...")
                        sprint("Agent says: Goodbye! Shutting down guard system.")
                        self.guard_agent.respond("Goodbye! Shutting down guard system.")

        finally:
            # Clean up resources
            sprint("Shutting down guard system...")
            self.face_guard.cleanup()

    def verify_set_state_loop(self):
        if not self.state == "IDLE":
            return True

        success, verified_name = self.face_guard.verify_and_activate(
            duration=1.0, min_fraction=0.5, mirror=False
        )

        if success:
            sprint(f"Trusted person '{verified_name}' verified. Activating guard mode.")
            try:
                setattr(self.guard_agent, "speaker", verified_name)
            except Exception:
                return False
            self.guard_agent.activate_guard_mode()
            self.state = "TRUSTED"
            return True
        else:
            ret, frame = self.face_guard.cap.read()
            if ret:
                detections = self.face_guard.who_is_there(frame)
                if detections:
                    sprint("INTRUDER DETECTED", type="e")
                    self.guard_agent.respond(
                        "INTRUDER ALERT! Unauthorized person detected. Access denied!"
                    )

                    for detection in detections:
                        if detection["is_intruder"]:
                            self.face_guard.save_intruder_face(frame, detection)
                            sprint(
                                f"Saved intruder face with confidence {detection['confidence']:.2f}"
                            )
                else:
                    sprint(
                        "Verification failed - no face detected.",
                        type="w",
                    )
                    self.guard_agent.respond(
                        "No person detected. Please position yourself in front of the camera."
                    )
            else:
                sprint(
                    "Verification failed. Guard mode not activated.",
                    type="e",
                )
                self.guard_agent.respond("Verification failed. Access denied.")
            self.state = "INTRUDER"
            return True


if __name__ == "__main__":
    system = GuardAgent()
    try:
        system.run()
    except KeyboardInterrupt:
        sprint("System interrupted by user")
        system.face_guard.cleanup()
