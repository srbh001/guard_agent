import time
import cv2
import threading
import signal
import sys
import atexit
from enum import Enum
from guard_audio import GuardAudio
from guard_face import FaceGuard
from sprint import sprint, set_gui_instance
from llm import GenerativeRoomGuardAgent
from gui import GuardGUI


class SystemState(Enum):
    """System states for the guard agent"""

    IDLE = "IDLE"  # Listening, not monitoring
    TRUSTED = "TRUSTED"  # Verified person in control
    INTRUDER = "INTRUDER"  # Unauthorized person detected
    MONITORING = "MONITORING"  # Actively monitoring


class GuardAgent:
    def __init__(self, camera_index: int = 0):
        known = {
            "Saurabh": "saurabh.jpg",
            # "Cherish": "cherish.jpg",
        }
        self.face_guard = FaceGuard(
            known_faces=known, threshold=0.4, camera_index=camera_index
        )
        self.guard_agent = GuardAudio(model_size="tiny")
        self.llm_agent = GenerativeRoomGuardAgent(agent_name="Guard-17")
        self.camera_index = camera_index
        self.state = SystemState.IDLE
        self.running = False
        self.audio_thread = None
        self.shutdown_event = threading.Event()
        self._state_lock = threading.Lock()

        self.gui = GuardGUI(self.face_guard)
        set_gui_instance(self.gui)

        # Set initial GUI state to IDLE
        self.gui.set_system_state("IDLE")

        # Set exit callback for GUI
        self.gui.set_exit_callback(self._gui_exit_handler)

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

    def _gui_exit_handler(self):
        """Handle GUI window close event."""
        sprint("GUI close requested, initiating shutdown...")
        # Set shutdown flags for graceful exit
        self.running = False
        self.shutdown_event.set()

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

                    if current_state == SystemState.IDLE:
                        # IDLE state: System is listening but not monitoring
                        if (
                            any(ac in command for ac in ACTIVATE_COMMANDS)
                            and "room" in command
                        ):
                            sprint("Switching to MONITORING state...")
                            with self._state_lock:
                                self.state = SystemState.MONITORING
                            self.gui.set_system_state("MONITORING")
                            sprint("Now monitoring room...")
                            if self.guard_agent.is_running:
                                self.guard_agent.respond(
                                    "Monitoring activated. Room is now being watched."
                                )

                        elif "exit" in command or "quit" in command:
                            sprint("Goodbye! Shutting down guard system.")
                            if self.guard_agent.is_running:
                                self.guard_agent.respond("Goodbye! Shutting down.")
                            # Set flags to exit gracefully
                            self.running = False
                            self.shutdown_event.set()
                            # Trigger GUI close if it's still running
                            if hasattr(self, "gui") and self.gui:
                                try:
                                    self.gui.root.quit()
                                except Exception:
                                    pass
                            break

                    elif current_state == SystemState.TRUSTED:
                        # TRUSTED state: Verified person is in control
                        # Check if person is still present
                        if self.face_guard.cap and self.face_guard.cap.isOpened():
                            ret, frame = self.face_guard.cap.read()
                            if ret:
                                detections = self.face_guard.who_is_there(frame)

                                # If no person detected, go back to MONITORING
                                if not detections:
                                    sprint(
                                        "No person detected. "
                                        "Returning to MONITORING state..."
                                    )
                                    with self._state_lock:
                                        self.state = SystemState.MONITORING
                                    self.gui.set_system_state("MONITORING")
                                    if self.guard_agent.is_running:
                                        self.guard_agent.respond(
                                            "Returning to monitoring mode."
                                        )
                                    continue

                                if detections:
                                    intruder_detected = [
                                        d for d in detections if d["is_intruder"]
                                    ]

                                    if intruder_detected:
                                        detection = intruder_detected[0]
                                        self.face_guard.save_intruder_face(
                                            frame, detection
                                        )
                                        sprint(
                                            f"INTRUDER detected! Switching to "
                                            f"INTRUDER state."
                                        )
                                        with self._state_lock:
                                            self.state = SystemState.INTRUDER
                                        self.gui.set_system_state("INTRUDER")
                                        if self.guard_agent.is_running:
                                            self.guard_agent.respond(
                                                "INTRUDER ALERT! "
                                                "Unauthorized person detected!"
                                            )
                                        continue

                        #
                        # if (
                        #     any(ac in command for ac in ACTIVATE_COMMANDS)
                        #     and "room" in command
                        # ):
                        #     # Activate monitoring
                        #     sprint("Activating room monitoring...")
                        #     if hasattr(self.guard_agent, "activate_guard_mode"):
                        #         self.guard_agent.activate_guard_mode()

                        elif "stop" in command or "deactivate" in command:
                            # Deactivate monitoring and return to IDLE
                            sprint("Deactivating monitoring, returning to IDLE...")
                            if hasattr(self.guard_agent, "deactivate_guard_mode"):
                                self.guard_agent.deactivate_guard_mode()
                            with self._state_lock:
                                self.state = SystemState.IDLE
                            self.gui.set_system_state("IDLE")
                            sprint("System returned to IDLE state")

                        elif "exit" in command or "quit" in command:
                            sprint("Exiting guard mode...")
                            if self.guard_agent.is_running:
                                self.guard_agent.respond(
                                    "Goodbye! Shutting down guard system."
                                )
                            # Set flags to exit gracefully
                            self.running = False
                            self.shutdown_event.set()
                            # Trigger GUI close if it's still running
                            if hasattr(self, "gui") and self.gui:
                                try:
                                    self.gui.root.quit()
                                except Exception:
                                    pass
                            break

                    elif current_state == SystemState.MONITORING:
                        # MONITORING state: Actively watching for faces
                        # Check for faces continuously
                        if self.face_guard.cap and self.face_guard.cap.isOpened():
                            ret, frame = self.face_guard.cap.read()
                            if ret:
                                detections = self.face_guard.who_is_there(frame)

                                if detections:
                                    # Check if any trusted person is detected
                                    trusted_detected = [
                                        d for d in detections if not d["is_intruder"]
                                    ]
                                    intruder_detected = [
                                        d for d in detections if d["is_intruder"]
                                    ]

                                    if trusted_detected:
                                        # Trusted person found, switch to TRUSTED
                                        verified_person = trusted_detected[0]["name"]
                                        sprint(
                                            f"Trusted person '{verified_person}' "
                                            f"detected! Switching to TRUSTED."
                                        )
                                        with self._state_lock:
                                            self.state = SystemState.TRUSTED
                                        self.gui.set_system_state("TRUSTED")
                                        if self.guard_agent.is_running:
                                            self.guard_agent.respond(
                                                f"Welcome {verified_person}! "
                                                f"You now have control."
                                            )
                                        setattr(
                                            self.guard_agent,
                                            "speaker",
                                            verified_person,
                                        )
                                        continue

                                    elif intruder_detected:
                                        # Only intruder detected, no trusted person
                                        detection = intruder_detected[0]
                                        self.face_guard.save_intruder_face(
                                            frame, detection
                                        )
                                        sprint(
                                            f"INTRUDER detected! Switching to "
                                            f"INTRUDER state."
                                        )
                                        with self._state_lock:
                                            self.state = SystemState.INTRUDER
                                        self.gui.set_system_state("INTRUDER")
                                        if self.guard_agent.is_running:
                                            self.guard_agent.respond(
                                                "INTRUDER ALERT! "
                                                "Unauthorized person detected!"
                                            )
                                        continue
                                # If no detections, stay in MONITORING

                        # Handle stop command to go back to IDLE
                        if "stop" in command or "deactivate" in command:
                            sprint("Deactivating monitoring, returning to IDLE...")
                            with self._state_lock:
                                self.state = SystemState.IDLE
                            self.gui.set_system_state("IDLE")
                            sprint("System returned to IDLE state")
                            if self.guard_agent.is_running:
                                self.guard_agent.respond("Monitoring deactivated.")

                        elif "exit" in command or "quit" in command:
                            sprint("Exiting guard mode...")
                            if self.guard_agent.is_running:
                                self.guard_agent.respond(
                                    "Goodbye! Shutting down guard system."
                                )
                            # Set flags to exit gracefully
                            self.running = False
                            self.shutdown_event.set()
                            # Trigger GUI close if it's still running
                            if hasattr(self, "gui") and self.gui:
                                try:
                                    self.gui.root.quit()
                                except Exception:
                                    pass
                            break

                    elif current_state == SystemState.INTRUDER:
                        # INTRUDER state: LLM handles interaction
                        # Check if a verified person appears
                        if self.face_guard.cap and self.face_guard.cap.isOpened():
                            ret, frame = self.face_guard.cap.read()
                            if ret:
                                detections = self.face_guard.who_is_there(frame)
                                trusted_detected = [
                                    d for d in detections if not d["is_intruder"]
                                ]

                                if trusted_detected:
                                    # Verified person appeared!
                                    verified_person = trusted_detected[0]["name"]
                                    sprint(
                                        f"Verified person '{verified_person}' "
                                        "detected! Switching to TRUSTED state."
                                    )
                                    with self._state_lock:
                                        self.state = SystemState.TRUSTED
                                    self.gui.set_system_state("TRUSTED")
                                    if self.guard_agent.is_running:
                                        self.guard_agent.respond(
                                            f"Welcome {verified_person}! "
                                            f"Access granted. "
                                            f"You now have control."
                                        )
                                    setattr(
                                        self.guard_agent,
                                        "speaker",
                                        verified_person,
                                    )
                                    continue

                        # LLM handles all intruder interactions
                        # Only process if there's actual command content
                        if command.strip():
                            agent_response = self.llm_agent.respond(command)
                            sprint("AGENT says: " + agent_response, "w")
                            if self.guard_agent.is_running:
                                self.guard_agent.respond(agent_response)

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
            # Clean up audio (avoid thread join issue by not calling stop)
            if hasattr(self, "guard_agent") and self.guard_agent:
                if self.guard_agent.is_running:
                    self.guard_agent.is_running = False
                    try:
                        self.guard_agent.cleanup()
                    except Exception as e:
                        sprint(f"Error in audio cleanup: {e}", "w")
            sprint("Audio processing stopped")

    def verify_set_state_loop(self):
        """
        Attempt to verify identity via face recognition.
        - If verified: go to TRUSTED state
        - If intruder: go to INTRUDER state, save pic once,
          allow verified person to override
        """
        with self._state_lock:
            if self.state != SystemState.IDLE:
                sprint(
                    f"Already in {self.state.value} state, skipping verification",
                    type="w",
                )
                return

        success, verified_name = self.face_guard.verify_and_activate(
            duration=1.0, min_fraction=0.5, mirror=False
        )

        if success:
            # Verified person detected
            with self._state_lock:
                self.state = SystemState.TRUSTED
            sprint(f"Trusted person '{verified_name}' verified. Ready for commands.")
            try:
                setattr(self.guard_agent, "speaker", verified_name)
                if self.guard_agent.is_running:
                    self.guard_agent.respond(
                        f"Welcome {verified_name}. I'm ready for your commands."
                    )
            except Exception as e:
                sprint(f"Error setting speaker: {e}", "e")
        else:
            # No verified person, check for intruder
            if not self.face_guard or not self.face_guard.cap:
                sprint("Camera not available", type="e")
                return

            ret, frame = self.face_guard.cap.read()
            if ret:
                detections = self.face_guard.who_is_there(frame)
                if detections:
                    intruder_found = False
                    for detection in detections:
                        if detection["is_intruder"]:
                            intruder_found = True
                            # Save intruder pic ONCE
                            self.face_guard.save_intruder_face(frame, detection)
                            sprint(
                                f"Intruder detected with confidence "
                                f"{detection['confidence']:.2f}"
                            )
                            break

                    if intruder_found:
                        sprint("INTRUDER DETECTED - entering INTRUDER state")
                        with self._state_lock:
                            self.state = SystemState.INTRUDER
                        if self.guard_agent.is_running:
                            self.guard_agent.respond(
                                "INTRUDER ALERT! Unauthorized person "
                                "detected. Access denied!"
                            )
                    else:
                        # Trusted person detected but verification failed
                        sprint(
                            "Verification failed but no intruder. Try again.",
                            type="w",
                        )
                else:
                    sprint(
                        "Verification failed - no face detected.",
                        type="w",
                    )
                    if self.guard_agent.is_running:
                        self.guard_agent.respond(
                            "No person detected. "
                            "Please position yourself in front of the camera."
                        )
            else:
                sprint(
                    "Verification failed - could not read from camera.",
                    type="e",
                )
                if self.guard_agent.is_running:
                    self.guard_agent.respond("Verification failed. Access denied.")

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
        except KeyboardInterrupt:
            sprint("Keyboard interrupt received")
        finally:
            # Ensure cleanup happens
            if self.running:
                self.stop()

            # Wait a bit for threads to finish
            time.sleep(0.3)

            sprint("System exit complete")
            sys.exit(0)

    def _signal_handler(self, signum, frame):
        """Handle system signals for clean shutdown."""
        sprint(f"Received signal {signum}, shutting down...")
        self.stop()
        sys.exit(0)

    def stop(self):
        """Stop the guard system."""
        if not self.running:
            return

        sprint("Shutting down guard system...")
        self.running = False
        self.shutdown_event.set()

        # Check if we're being called from the audio thread
        is_audio_thread = (
            threading.current_thread() == self.audio_thread
            if self.audio_thread
            else False
        )

        # Stop face guard monitoring first
        if hasattr(self, "face_guard") and self.face_guard:
            try:
                self.face_guard.stop_continuous_monitoring()
            except Exception as e:
                sprint(f"Error stopping face guard monitoring: {e}", "w")

        # Stop audio system
        if hasattr(self, "guard_agent") and self.guard_agent:
            try:
                self.guard_agent.stop()
            except Exception as e:
                sprint(f"Error stopping audio: {e}", "w")

        # Wait for audio thread (only if not called from audio thread)
        if not is_audio_thread and self.audio_thread and self.audio_thread.is_alive():
            sprint("Waiting for audio thread to finish...")
            self.audio_thread.join(timeout=2.0)
            if self.audio_thread.is_alive():
                sprint("Audio thread did not finish in time", "w")

        # Clean up face guard camera
        if hasattr(self, "face_guard") and self.face_guard:
            try:
                self.face_guard.cleanup()
            except Exception as e:
                sprint(f"Error cleaning up face guard: {e}", "w")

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
