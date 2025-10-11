import time
import cv2
import threading
import signal
import sys
import atexit
from guard_audio import GuardAudio
from guard_face import FaceGuard
from sprint import sprint, set_gui_instance
from llm import GenerativeRoomGuardAgent
from gui import GuardGUI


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
        self.running = False
        self.audio_thread = None
        self.shutdown_event = threading.Event()
        self._state_lock = threading.Lock()

        self.gui = GuardGUI(self.face_guard)
        set_gui_instance(self.gui)

        self.face_guard.start_continuous_monitoring()

        atexit.register(self.cleanup)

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

    def run_audio_loop(self):
        """Run the audio processing loop in a separate thread."""
        try:
            self.guard_agent.start()

            while self.running and not self.shutdown_event.is_set():
                try:
                    command = self.guard_agent.record_and_transcribe(duration=5)
                    if not command:  # Skip empty commands
                        continue

                    ACTIVATE_COMMANDS = ["activate", "guard", "start", "monitor"]

                    with self._state_lock:
                        current_state = self.state

                    if current_state == "IDLE":
                        if (
                            any(ac in command for ac in ACTIVATE_COMMANDS)
                            and "room" in command
                        ):
                            sprint("Activating room guard mode...")

                            THRESHOLD = 3  # Reduced attempts
                            for i in range(THRESHOLD):
                                if self.shutdown_event.is_set():
                                    break
                                a = self.verify_set_state_loop()
                                if a:
                                    break

                        elif "stop" in command or "deactivate" in command:
                            if hasattr(self.guard_agent, "deactivate_guard_mode"):
                                self.guard_agent.deactivate_guard_mode()
                        elif "exit" in command or "quit" in command:
                            sprint("Goodbye! Shutting down guard system.")
                            self.stop()
                            break

                    elif current_state == "INTRUDER":
                        agent_response = self.llm_agent.respond(command)
                        sprint("AGENT says: " + agent_response, "w")
                        if self.guard_agent.is_running:
                            self.guard_agent.respond(agent_response)

                    elif current_state == "TRUSTED":
                        if "exit" in command:
                            sprint("Exiting guard mode...")
                            sprint("Agent says: Goodbye! Shutting down guard system.")
                            if self.guard_agent.is_running:
                                self.guard_agent.respond(
                                    "Goodbye! Shutting down guard system."
                                )
                            self.stop()
                            break

                    # Small delay to prevent excessive CPU usage
                    if not self.shutdown_event.wait(0.1):
                        continue
                    else:
                        break

                except Exception as inner_e:
                    sprint(f"Audio loop inner error: {str(inner_e)}", "e")
                    time.sleep(1)  # Brief pause before retrying

        except Exception as e:
            sprint(f"Audio loop error: {str(e)}", "e")
        finally:
            self.guard_agent.stop()
            sprint("Audio processing stopped")

    def verify_set_state_loop(self):
        with self._state_lock:
            if not self.state == "IDLE":
                return True

        success, verified_name = self.face_guard.verify_and_activate(
            duration=1.0, min_fraction=0.5, mirror=False
        )

        if success:
            with self._state_lock:
                self.state = "TRUSTED"
            sprint(f"Trusted person '{verified_name}' verified. Activating guard mode.")
            try:
                setattr(self.guard_agent, "speaker", verified_name)
                if hasattr(self.guard_agent, "activate_guard_mode"):
                    self.guard_agent.activate_guard_mode()
            except Exception as e:
                sprint(f"Error setting speaker: {e}", "e")
                return False
            return True
        else:
            if not self.face_guard or not self.face_guard.cap:
                return False

            ret, frame = self.face_guard.cap.read()
            if ret:
                detections = self.face_guard.who_is_there(frame)
                if detections:
                    sprint("INTRUDER DETECTED", type="e")
                    if self.guard_agent.is_running:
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
                    if self.guard_agent.is_running:
                        self.guard_agent.respond(
                            "No person detected. Please position yourself in front of the camera."
                        )
            else:
                sprint(
                    "Verification failed. Guard mode not activated.",
                    type="e",
                )
                if self.guard_agent.is_running:
                    self.guard_agent.respond("Verification failed. Access denied.")

            with self._state_lock:
                self.state = "INTRUDER"
            return True

    def start(self):
        """Start the guard system."""
        self.running = True
        self.shutdown_event.clear()

        self.audio_thread = threading.Thread(
            target=self.run_audio_loop,
            daemon=False,  # Changed to False for proper cleanup
            name="AudioThread",
        )
        self.audio_thread.start()

        sprint("Guard system started with GUI interface")

        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        try:
            # Run the GUI (this blocks until GUI is closed)
            self.gui.run()
        finally:
            self.stop()

    def _signal_handler(self, signum, frame):
        """Handle system signals for clean shutdown."""
        sprint(f"Received signal {signum}, shutting down...")
        self.stop()
        sys.exit(0)

    def stop(self):
        """Stop the guard system."""
        if not self.running:
            return

        self.running = False
        self.shutdown_event.set()
        sprint("Shutting down guard system...")

        # Stop audio first
        if hasattr(self, "guard_agent"):
            self.guard_agent.stop()

        # Wait for audio thread to finish
        if self.audio_thread and self.audio_thread.is_alive():
            sprint("Waiting for audio thread to finish...")
            self.audio_thread.join(timeout=3.0)
            if self.audio_thread.is_alive():
                sprint("Audio thread did not finish in time", "w")

        # Clean up face guard
        if hasattr(self, "face_guard"):
            self.face_guard.cleanup()

        sprint("Guard system shutdown complete")

    def cleanup(self):
        """Emergency cleanup function."""
        try:
            self.stop()
        except Exception as e:
            print(f"Error during cleanup: {e}")


def main():
    """Main entry point for the application."""
    system = GuardAgent()
    try:
        system.start()
    except KeyboardInterrupt:
        sprint("System interrupted by user")
        system.stop()
    except Exception as e:
        sprint(f"System error: {str(e)}", "e")
        system.stop()


if __name__ == "__main__":
    main()
