import whisper
import sounddevice as sd
import numpy as np
from sprint import sprint
import gtts
import os
from pydub import AudioSegment
import io
import threading
import atexit


class GuardAudio:
    def __init__(self, model_size="tiny"):
        self.speaker = None
        self.state = "IDLE"
        self.model = whisper.load_model(model_size)
        self.fs = 16000
        self.is_running = False
        self._audio_lock = threading.Lock()

        # Register cleanup function
        atexit.register(self.cleanup)

    def cleanup(self):
        """Clean up audio resources."""
        try:
            self.is_running = False
            # Stop all audio playback and recording
            sd.stop()
            sprint("Audio resources cleaned up")
        except Exception as e:
            sprint(f"Error cleaning up audio: {e}", "e")

    def respond(self, text):
        """Generate and play audio response with proper resource management."""
        if not self.is_running:
            return

        try:
            with self._audio_lock:
                sprint(f"Agent says: {text}")

                gtts_obj = gtts.gTTS(text)
                mp3_fp = io.BytesIO()
                gtts_obj.write_to_fp(mp3_fp)
                mp3_fp.seek(0)

                audio = AudioSegment.from_file(mp3_fp, format="mp3")
                samples = np.array(audio.get_array_of_samples()).astype(np.float32)

                if len(samples.shape) > 1:
                    samples = samples.mean(axis=1)

                samples = samples / np.iinfo(np.int16).max  # normalize to -1..1

                sd.play(samples, samplerate=audio.frame_rate)
                sd.wait()

                mp3_fp.close()

        except Exception as e:
            sprint(f"Error in audio response: {e}", "e")

    def record_and_transcribe(self, duration=5):
        """Record and transcribe audio with simplified processing."""
        if not self.is_running:
            return ""

        try:
            sprint("Listening...")

            # Record audio without excessive locking
            audio = sd.rec(
                int(duration * self.fs), samplerate=self.fs, channels=1, dtype="float32"
            )
            sd.wait()

            audio_data = audio.flatten()
            if len(audio_data) == 0:
                return ""

            result = self.model.transcribe(
                audio_data,
                fp16=False,
                language="en",
                condition_on_previous_text=False,  # Helps with accuracy
                no_speech_threshold=0.6,  # Reduce false transcriptions
            )

            command = result["text"].lower().strip()
            if command and len(command) > 1:  # Only log meaningful commands
                sprint(f"Heard: {command}", type="i")
            return command

        except Exception as e:
            sprint(f"Audio error: {str(e)}", "e")
            return ""

    def start(self):
        """Start the audio system."""
        self.is_running = True
        sprint("Audio system started")

    def stop(self):
        """Stop the audio system."""
        self.is_running = False
        self.cleanup()
        sprint("Audio system stopped")

    def activate_guard_mode(self):
        if self.state == "IDLE" or self.state == "TRUSTED":
            self.state = "GUARD_MODE"
            msg = "Guard mode activated!"
            sprint(msg)
            self.respond(msg)
        else:
            msg = "Guard mode is already on."
            sprint(msg, type="w")
            self.respond(msg)

    def deactivate_guard_mode(self):
        if self.state == "GUARD_MODE":
            self.state = "IDLE"
            msg = "Guard mode deactivated!"
            sprint(msg)
            self.respond(msg)
        else:
            msg = "Guard mode is already off."
            sprint(msg, type="w")
            self.respond(msg)

    def run(self):
        activate_keywords = ["room", "activate", "active", "start"]

        while True:
            command = self.record_and_transcribe(duration=5)

            if "guard" in command and any(
                word in command for word in activate_keywords
            ):
                self.activate_guard_mode()
            elif "stop" in command or "deactivate" in command:
                self.deactivate_guard_mode()
            elif "exit" in command or "quit" in command:
                msg = "Goodbye! Exiting guard mode."
                sprint(msg)
                self.respond(msg)
                break


if __name__ == "__main__":
    agent = GuardAgent(model_size="tiny")
    agent.run()
