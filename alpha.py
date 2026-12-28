
import os
import re
import time
import json
import asyncio
import sqlite3
import tempfile
import urllib.request
import msvcrt
import numpy as np
import speech_recognition as sr
import edge_tts
import pygame

from pathlib import Path
from faster_whisper import WhisperModel

# ==========================================
# ALPHA 2.1 CONFIGURATION
# ==========================================

NAME = "ALPHA"
MODEL = "qwen2.5:1.5b"
VOICE = "en-IN-NeerjaNeural"
FOLLOW_UP_TIME = 60

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

DB_PATH = Path(__file__).with_name("alpha_memory.db")

# ==========================================
# INITIALIZATION
# ==========================================

print("Initializing ALPHA 2.1...")
print("Loading speech recognition model...")

whisper = WhisperModel(
    "base.en",
    device="cpu",
    compute_type="int8"
)

recognizer = sr.Recognizer()
recognizer.pause_threshold = 0.7
recognizer.dynamic_energy_threshold = True

pygame.mixer.init()

db = sqlite3.connect(DB_PATH)

db.execute("""
CREATE TABLE IF NOT EXISTS memory (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
)
""")

db.commit()

history = []

# ==========================================
# PERMANENT MEMORY
# ==========================================

def remember(key, value):
    db.execute(
        "INSERT OR REPLACE INTO memory VALUES (?, ?)",
        (key, value)
    )
    db.commit()


def recall():
    return dict(
        db.execute(
            "SELECT key, value FROM memory"
        ).fetchall()
    )


def memory_command(question):

    match = re.search(
        r"my favou?rite colou?r is (.+)",
        question,
        re.IGNORECASE
    )

    if match:
        value = match.group(1).strip(" .!?")
        remember("favourite colour", value)

        return (
            f"I will remember that your "
            f"favourite colour is {value}."
        )

    if re.search(
        r"what is my favou?rite colou?r",
        question,
        re.IGNORECASE
    ):
        value = recall().get("favourite colour")

        if value:
            return f"Your favourite colour is {value}."

        return "You haven't told me your favourite colour yet."

    match = re.search(
        r"remember that (.+)",
        question,
        re.IGNORECASE
    )

    if match:
        fact = match.group(1).strip(" .!?")

        remember(
            f"fact_{time.time_ns()}",
            fact
        )

        return "I will remember that, Pranay."

    return None


# ==========================================
# NATURAL FEMALE VOICE
# ==========================================

async def speak(text):

    start = time.perf_counter()

    fd, filename = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)

    loaded = False

    try:
        voice = edge_tts.Communicate(
            text,
            VOICE,
            rate="+5%"
        )

        await asyncio.wait_for(
            voice.save(filename),
            timeout=20
        )

        print(
            f"Voice preparation: "
            f"{time.perf_counter() - start:.2f}s"
        )

        pygame.mixer.music.load(filename)
        loaded = True

        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            await asyncio.sleep(0.05)

    except Exception as e:
        print("Voice error:", e)

    finally:
        pygame.mixer.music.stop()

        if loaded:
            pygame.mixer.music.unload()

        if os.path.exists(filename):
            try:
                os.remove(filename)
            except OSError:
                pass


# ==========================================
# OFFLINE SPEECH RECOGNITION
# ==========================================

def listen():

    try:
        with sr.Microphone(sample_rate=16000) as source:

            print("\nListening...")

            audio = recognizer.listen(
                source,
                timeout=3,
                phrase_time_limit=15
            )

        start = time.perf_counter()

        samples = np.frombuffer(
            audio.get_raw_data(
                convert_rate=16000,
                convert_width=2
            ),
            dtype=np.int16
        ).astype(np.float32) / 32768.0

        segments, _ = whisper.transcribe(
            samples,
            beam_size=3,
            language="en",
            initial_prompt="Alpha, Pranay, Python, SQL.",
            condition_on_previous_text=False,
            vad_filter=True,
            temperature=0.0
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        print(
            f"Speech recognition: "
            f"{time.perf_counter() - start:.2f}s"
        )

        if text:
            print("Pranay:", text)

        return text

    except sr.WaitTimeoutError:
        return ""

    except Exception as e:
        print("Microphone error:", e)
        time.sleep(0.5)
        return ""


# ==========================================
# LOCAL AI INTELLIGENCE
# ==========================================

def ask_ai(question):

    start = time.perf_counter()

    memory_answer = memory_command(question)

    if memory_answer:

        history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": memory_answer}
        ])

        return memory_answer

    system = {
        "role": "system",
        "content": (
            "Your name is ALPHA. "
            "You are Pranay's personal AI assistant. "
            "You are intelligent, friendly, confident "
            "and helpful. "
            "Always respond in English. "
            "Speak naturally like a personal assistant. "
            "Keep everyday answers short and clear. "
            "Give detailed explanations when requested. "
            "Remember the context of the conversation. "
            "Avoid unnecessary emojis and formatting. "
            "Never invent facts. "
            "Never claim to perform actions that "
            "you cannot actually perform. "
            f"Saved user memories: {json.dumps(recall())}"
        )
    }

    user_message = {
        "role": "user",
        "content": question
    }

    payload = {
        "model": MODEL,
        "messages": (
            [system] + history[-8:] + [user_message]
        ),
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.4,
            "num_predict": 120,
            "num_ctx": 2048
        }
    }

    try:
        request = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json"
            }
        )

        with urllib.request.urlopen(
            request,
            timeout=60
        ) as response:

            result = json.loads(response.read())

        answer = result["message"]["content"].strip()

        if not answer:
            raise ValueError("Empty AI response")

        history.extend([
            user_message,
            {
                "role": "assistant",
                "content": answer
            }
        ])

        if len(history) > 8:
            del history[:-8]

        print(
            f"AI processing: "
            f"{time.perf_counter() - start:.2f}s"
        )

        return answer

    except Exception as e:
        print("AI error:", e)

        return (
            "Sorry Pranay, I couldn't connect "
            "to my local AI engine."
        )


# ==========================================
# WAKE WORD DETECTION
# ==========================================

def detect_wake_word(question):

    return re.search(
        r"^\s*(?:(?:hey|hi|hello|okay|ok)[,\s]+)?"
        r"(?:alpha|alfa)\b",
        question,
        re.IGNORECASE
    )


# ==========================================
# KEYBOARD ACTIVATION
# ==========================================

def keyboard_activation():

    if msvcrt.kbhit():

        key = msvcrt.getwch()

        if key == " ":
            return True

    return False


# ==========================================
# MAIN ALPHA SYSTEM
# ==========================================

async def main():

    print("=" * 50)
    print("              ALPHA 2.1 ONLINE")
    print("=" * 50)
    print("Local AI: ENABLED")
    print("Offline hearing: ENABLED")
    print("Permanent memory: ENABLED")
    print("Wake word: HEY ALPHA")
    print("Follow-up mode: ENABLED")
    print("Manual activation: SPACEBAR")
    print("=" * 50)

    with sr.Microphone(sample_rate=16000) as source:

        print("Calibrating microphone...")
        print("Please remain silent for one second.")

        recognizer.adjust_for_ambient_noise(
            source,
            duration=1
        )

    print("Warming up local AI...")

    ask_ai("Say ready.")
    history.clear()

    greeting = (
        "Hello Pranay. Alpha is online. "
        "All systems are initialized."
    )

    print("\nALPHA:", greeting)

    await speak(greeting)

    active_until = 0

    print("\nWaiting for Hey Alpha...")
    print("Press SPACEBAR for manual activation.")

    while True:

        # Manual activation fallback

        if keyboard_activation():

            print("\nALPHA ACTIVATED")

            await speak("Yes, Pranay?")

            active_until = (
                time.monotonic() + FOLLOW_UP_TIME
            )

        question = listen()

        if not question:
            continue

        lower = question.lower().strip(" .!?")

        # Shutdown commands

        if lower in [
            "stop alpha",
            "shutdown alpha",
            "exit alpha",
            "goodbye alpha"
        ]:

            await speak(
                "Goodbye, Pranay. Alpha going offline."
            )

            break

        # Wake word detection

        wake = detect_wake_word(question)

        if wake:

            print("\nWAKE WORD DETECTED")

            question = question[wake.end():].strip(
                " ,.!?"
            )

            active_until = (
                time.monotonic() + FOLLOW_UP_TIME
            )

            if not question:

                await speak("Yes, Pranay?")

                active_until = (
                    time.monotonic() + FOLLOW_UP_TIME
                )

                continue

        elif time.monotonic() > active_until:

            print("Standby: Say Hey Alpha or press SPACEBAR.")

            continue

        # Sleep mode

        if question.lower().strip(" .!?") in [
            "go to sleep",
            "sleep alpha",
            "standby",
            "standby mode"
        ]:

            await speak(
                "Entering standby mode. "
                "Call me whenever you need me."
            )

            active_until = 0

            continue

        # Direct identity response

        if question.lower().strip(" .!?") in [
            "what is your name",
            "who are you"
        ]:

            answer = (
                "I am Alpha, your personal AI assistant."
            )

        else:

            answer = ask_ai(question)

        # Speak the response

        print("\nALPHA:", answer)

        await speak(answer)

        # Extend follow-up conversation

        active_until = (
            time.monotonic() + FOLLOW_UP_TIME
        )


# ==========================================
# START ALPHA
# ==========================================

try:

    asyncio.run(main())

except KeyboardInterrupt:

    print("\nALPHA offline.")

finally:

    db.close()
    pygame.mixer.quit()
