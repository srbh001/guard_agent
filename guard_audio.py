import whisper
import sounddevice as sd
import numpy as np
from sprint import sprint
import gtts
import os
from pydub import AudioSegment
import io


class GuardAudio:
    def __init__(self, model_size="tiny"):
        self.speaker = None
        self.state = "IDLE"
        self.model = whisper.load_model(model_size)
        self.fs = 16000

    def respond(self, text):
        sprint(f"Agent says: {text}")
        gtts_obj = gtts.gTTS(text)
        mp3_fp = io.BytesIO()
        gtts_obj.write_to_fp(mp3_fp)
        mp3_fp.seek(0)

        audio = AudioSegment.from_file(mp3_fp, format="mp3")
        samples = np.array(audio.get_array_of_samples()).astype(np.float32)
        samples = samples / np.iinfo(np.int16).max  # normalize to -1..1

        sd.play(samples, samplerate=audio.frame_rate)
        sd.wait()

    def record_and_transcribe(self, duration=5):
        sprint("Listening...")
        audio = sd.rec(
            int(duration * self.fs), samplerate=self.fs, channels=1, dtype="float32"
        )
        sd.wait()

        result = self.model.transcribe(audio.flatten(), fp16=False, language="en")
        command = result["text"].lower().strip()
        sprint(command, type="i")
        return command

    def activate_guard_mode(self):
        if self.state == "IDLE":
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
