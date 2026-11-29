import os
import pyttsx3

BASE = os.path.dirname(os.path.abspath(__file__))

LINES = {
    "sleeping.wav": "Wake up! Stop sleeping and study right now!",
    "phone.wav": "Put the phone down! Bro, study!",
    "lookaway.wav": "Hey! Look at your book! What are you doing?",
}

engine = pyttsx3.init()
engine.setProperty("rate", 170)    # speed: lower = slower
engine.setProperty("volume", 1.0)

# Uncomment to list and pick a different voice:
# for i, v in enumerate(engine.getProperty("voices")):
#     print(i, v.name)
# engine.setProperty("voice", engine.getProperty("voices")[1].id)

for filename, text in LINES.items():
    engine.save_to_file(text, os.path.join(BASE, filename))

engine.runAndWait()
print("Done! Voice files created.")