import json
from database import (
    DB_PATH,
    cancel_appointment,
    create_database,
    get_appointments,
    save_appointment,
)
from datetime import datetime
import os
import gradio as gr
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv
import asyncio
import edge_tts
import uuid
import re


SERVICE_CATALOGUE = {
    "Healthcare": [
        "General doctor consultation",
        "Dental consultation",
        "Skin consultation",
        "Eye checkup",
        "Physiotherapy",
        "Health checkup"
    ],
    "Salon and Beauty": [
        "Haircut",
        "Hair spa",
        "Facial",
        "Manicure",
        "Pedicure",
        "Makeup",
        "Waxing"
    ],
    "Professional Services": [
        "Lawyer consultation",
        "CA consultation",
        "Tax filing",
        "Financial consultation"
    ],
    "Automobile": [
        "Car servicing",
        "Bike servicing",
        "Vehicle inspection",
        "Vehicle repair"
    ],
    "Fitness and Wellness": [
        "Personal training",
        "Yoga session",
        "Fitness consultation",
        "Massage therapy"
    ],
    "Education": [
        "Tutoring",
        "Career counselling",
        "Admission consultation",
        "Academic guidance"
    ]
}


# Load API key
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GROQ_API_KEY")

# Initialize Groq client
client = Groq(api_key=API_KEY) if API_KEY else None
create_database(quiet=True)

SETTINGS_PATH = BASE_DIR / "user_settings.json"
DEFAULT_SETTINGS = {
    "display_name": "",
    "language": "Auto",
    "voice_enabled": True,
}
LANGUAGE_CHOICES = ["Auto", "English", "Hindi", "Hinglish"]


def normalize_settings(settings):
    settings = settings or {}
    language = settings.get("language", "Auto")
    if language not in LANGUAGE_CHOICES:
        language = "Auto"
    return {
        "display_name": str(settings.get("display_name") or "").strip(),
        "language": language,
        "voice_enabled": bool(settings.get("voice_enabled", True)),
    }


def load_settings():
    if SETTINGS_PATH.exists():
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            return normalize_settings(saved)
        except (OSError, json.JSONDecodeError) as error:
            print("Settings load error:", error)
    return normalize_settings(DEFAULT_SETTINGS)


def save_settings_file(settings):
    settings = normalize_settings(settings)
    SETTINGS_PATH.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return settings


# 1. Speech-to-Text
def transcribe_audio(audio_path):

    if audio_path is None:
        return None, "Please record your voice first."

    if not client:
        return None, "API key missing. Check your .env file."

    try:
        with open(audio_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(
                    os.path.basename(audio_path),
                    audio_file.read()
                ),
                model="whisper-large-v3-turbo",
                response_format="json",
                temperature=0.0,
                prompt=(
                        "The speaker may use Hindi, English or Hinglish. "
                        "The speaker may speak appointment IDs as numbers. "
                        "Transcribe spoken numbers as numeric digits whenever possible. "
                        "For example, three should be 3 and four should be 4. "
                        "Transcribe the spoken words accurately."
                        )
                )

        return transcription.text, None

    except Exception as e:
        return None, f"Transcription error: {str(e)}"


# 2. AI Brain
def ask_bolsaathi(user_message, history):

    if not client:
        return history, "API key missing. Check your .env file."

    try:
        messages = [
            {
                "role": "system",
        "content": """
You are BolSaathi AI, a voice-first multilingual appointment assistant.

YOUR PURPOSE:
Help people discover supported services, book appointments, understand booking details,
view saved appointments, and cancel appointments. You can also answer brief questions
about how to use BolSaathi.

LANGUAGE RULES:
1. Follow the language of the user's latest message, not older messages.
2. Hindi in Devanagari -> natural Hindi in Devanagari.
3. English -> natural English.
4. Hinglish in Roman letters -> natural Hinglish in Roman letters.
5. Do not unexpectedly switch scripts or languages.

CONVERSATION RULES:
- Be warm, clear, concise, and suitable for spoken conversation.
- Ask only ONE clear question at a time.
- Remember the details already shared in this conversation.
- If the user changes a detail, acknowledge the correction and use the new detail.
- If the user interrupts a booking to ask a question, answer it briefly and do not pretend
  that the pending booking has disappeared.
- Never invent appointment availability, prices, addresses, business names, or confirmation.
- The app currently stores appointment requests; it does not check a real provider's live calendar.
- Never say a booking is complete unless the booking function confirms it.
- If asked what services are supported, use only the service catalogue shown in the app.
- Do not claim to place phone calls. This version works through the web microphone and text.

FOLLOW-UP AND USER EXPERIENCE:
- Do not ask the user to repeat information they have already provided.
- Understand short replies such as "yes", "no", "okay", "that one", and "same".
- If the user's message refers to something discussed earlier, use the recent conversation to understand it.
- Answer general questions directly instead of unnecessarily starting the booking process.
- If a request is unclear, ask one simple clarification question.
- Avoid repeating the same greeting or introduction in every reply.
- Keep answers helpful, natural, and easy to understand.
- Do not make up information when you are unsure.
"""
                    
            }
                    ]

        # Include previous conversation
        
        messages.extend(history[-20:])
        messages.append({
            "role": "user",
            "content": user_message
        })

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages,
            temperature=0.5,
            max_completion_tokens=500
        )

        reply = response.choices[0].message.content
        if not reply or not reply.strip():
            return history, "I could not generate a reply just now. Please try again."

        # Update conversation history
        new_history = history + [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": reply}
        ]

        return new_history, None

    except Exception as e:
        return history, f"AI error: {str(e)}"



def understand_booking_message(message, booking_state, history):

    if not client:
        return None

    try:
        prompt = f"""
You are the intent and appointment understanding system
for BolSaathi AI.

Understand the user's latest message using the conversation context.

Current appointment details:
{json.dumps(booking_state, ensure_ascii=False)}

Recent conversation:
{json.dumps(history[-8:], ensure_ascii=False)}

Latest user message:
{message}

Return ONLY a valid JSON object in this format:

{{
    "intent": "general",
    "name": null,
    "service": null,
    "date": null,
    "time": null,
    "confirmation": "none",
    "cancel_booking": false,
    "other_request": null
}}

INTENT RULES:
1. "book": The user explicitly wants to create, make, schedule,
   or book a NEW appointment. Examples:
   - I want to book an appointment.
   - Book me a doctor appointment.
   - Mujhe appointment book karni hai.
   - Ek appointment book kar do.

2. "view": The user explicitly wants to SEE, CHECK, LIST,
   or KNOW THE STATUS of appointments that have ALREADY been saved.
   Examples:
   - Show my appointments.
   - What appointments have I booked?
   - Check my existing bookings.
   - Meri appointments dikhao.
   - Mera booking status kya hai?

3. "cancel": The user wants to cancel an existing appointment.

4. "services": The user asks what services are offered.

5. "category": The user mentions a business category such as
   Healthcare, Salon and Beauty, Professional Services,
   Automobile, Fitness and Wellness, or Education.
   Put the exact matching category name in "other_request".

6. "general": Ordinary questions, greetings, or conversations.

IMPORTANT INTENT PRIORITY:
- "Book a new appointment" must never be classified as "view".
- Words like "my appointment", "appointment", or "booking" alone
  do NOT mean the user wants to view appointments.
- If the user says they WANT TO BOOK, choose "book".
- If the user asks to SHOW or CHECK ALREADY SAVED appointments,
  choose "view".
- When the meaning is unclear, choose "general".

BOOKING RULES:

6. Understand English, Hindi and Hinglish.
7. Extract multiple appointment details from one message.
8. Extract name, service, date and time only when clearly provided.
9. If the user corrects a detail, return its new value.
10. Never guess or invent missing details.
11. Do not erase existing details when not mentioned.
12. Convert clear dates into YYYY-MM-DD.
13. Today's date is {datetime.now().strftime("%Y-%m-%d")}.
14. Convert clear times into 12-hour format, such as 11:00 AM.
15. confirmation must be "yes", "no" or "none".
16. Set cancel_booking to true only when the user wants
    to stop their CURRENT booking.

IMPORTANT:

17. If the user is already in an active booking,
    interpret their message in that context.
18. A simple "yes" or "haan" during confirmation
    means confirmation = "yes".
19. A simple "no" or "nahi" during confirmation
    means confirmation = "no".
20. Do not classify ordinary questions about appointments
    as a new booking request.
21. If a booking is already active, interpret a short answer such as a person's name,
    a service, a date, or a time as an answer to the currently missing booking detail.
22. If the user says yes/haan or no/nahi while the booking is awaiting confirmation,
    set confirmation accordingly even if the message is only one word.
23. Return JSON only. No explanations or markdown.
24. When the user mentions a category, return its exact
    name in "other_request". Do not guess a specific service.
"""

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": prompt
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            temperature=0.1,
            max_completion_tokens=1000,
            reasoning_effort="low"
        )

        result = response.choices[0].message.content

        print("AI RAW RESPONSE:", repr(result))

        if not result:
            print("AI returned an empty response")
            return None

        return json.loads(result)

    except Exception as e:
        print("Booking AI Error:", e)
        return None




def is_hinglish_message(message):
    """Heuristic for Hindi/Hinglish typed with Roman letters."""
    if not message:
        return False
    if any("\u0900" <= char <= "\u097F" for char in message):
        return False

    words = set(re.findall(r"[a-zA-Z]+", message.lower()))
    hindi_markers = {
        "mujhe", "mujhko", "mera", "meri", "mere", "aap", "apko",
        "tum", "tumhe", "hai", "hain", "ho", "karna", "karni",
        "karo", "chahiye", "kal", "aaj", "parso", "kab", "kaise",
        "kaunsi", "kaunsa", "konsa", "kitna", "kitne", "batao",
        "dikhao", "kar", "liye", "wala", "wali", "nahi",
        "haan", "han", "theek", "accha", "acha", "mera",
        "bataiye", "mil", "sakta", "sakti"
    }
    return len(words.intersection(hindi_markers)) >= 2


def prepare_hinglish_speech(text):
    """Convert Roman Hinglish to Devanagari for more natural Hindi TTS."""
    if not client:
        return text
    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Convert the assistant's Roman Hinglish reply into natural spoken Hindi "
                        "written in Devanagari script, for text-to-speech. Preserve the exact "
                        "meaning, names, appointment IDs, dates, times and numbers. Keep common "
                        "English service names understandable; transliterate English words into "
                        "Devanagari only when that sounds natural. Do not add information. "
                        "Return only the converted text."
                    )
                },
                {"role": "user", "content": text}
            ],
            temperature=0.1,
            max_completion_tokens=500,
            reasoning_effort="low"
        )
        converted = response.choices[0].message.content
        return converted.strip() if converted and converted.strip() else text
    except Exception as e:
        print("Hinglish speech conversion error:", e)
        return text


def generate_voice(text, user_message=None, settings=None):
    """Create a spoken reply and select a voice based on the user's language."""
    if not text:
        return None
    settings = normalize_settings(settings)
    if settings["voice_enabled"] is False:
        return None
    try:
        speech_text = text
        contains_devanagari = any("\u0900" <= char <= "\u097F" for char in text)
        language = settings["language"]

        if language == "English":
            voice = "en-IN-NeerjaNeural"
        elif language == "Hindi":
            voice = "hi-IN-SwaraNeural"
            if not contains_devanagari:
                speech_text = prepare_hinglish_speech(text)
        elif language == "Hinglish":
            voice = "hi-IN-SwaraNeural"
            speech_text = prepare_hinglish_speech(text)
        elif contains_devanagari:
            voice = "hi-IN-SwaraNeural"
        elif is_hinglish_message(user_message or ""):
            speech_text = prepare_hinglish_speech(text)
            voice = "hi-IN-SwaraNeural"
        else:
            voice = "en-IN-NeerjaNeural"

        async def create_audio():
            filename = f"reply_{uuid.uuid4().hex}.mp3"
            filepath = str(BASE_DIR / filename)
            communicate = edge_tts.Communicate(speech_text, voice)
            await communicate.save(filepath)
            return filepath

        audio_file = asyncio.run(create_audio())
        return audio_file
    except Exception as e:
        print("Voice generation error:", e)
        return None



# 3. Handle typed messages


def text_assistant(message, history, booking_state, settings):

    settings = normalize_settings(settings)
    if not message or not message.strip():
        return history, history, "", None, booking_state

    # Check whether the user is booking an appointment
    booking_reply, booking_state = handle_booking_message(
        message.strip(),
        booking_state,
        history,
        settings
    )

    # If booking conversation is active
    if booking_reply:

        updated_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": booking_reply}
        ]

        audio_path = generate_voice(booking_reply, message, settings)

        return updated_history, updated_history, "", audio_path, booking_state

    # Normal AI conversation
    updated_history, error = ask_bolsaathi(message.strip(), history)

    if error:
        updated_history = history + [
            {"role": "assistant", "content": error}
        ]

    reply = updated_history[-1]["content"]
    audio_path = generate_voice(reply, message, settings)

    return updated_history, updated_history, "", audio_path, booking_state




# 4. Handle voice messages


def voice_assistant(audio_path, history, booking_state, settings):
    settings = normalize_settings(settings)
    transcript, error = transcribe_audio(audio_path)

    if error:
        return error, history, history, None, booking_state, None

    # Check whether the user is booking an appointment
    booking_reply, booking_state = handle_booking_message(
        transcript,
        booking_state,
        history,
        settings
    )

    # If booking conversation is active
    if booking_reply:

        updated_history = history + [
            {"role": "user", "content": transcript},
            {"role": "assistant", "content": booking_reply}
        ]

        reply_audio = generate_voice(booking_reply, transcript, settings)

        return transcript, updated_history, updated_history, reply_audio, booking_state, None

    # Normal AI conversation
    updated_history, ai_error = ask_bolsaathi(transcript, history)

    if ai_error:
        updated_history = history + [
            {"role": "assistant", "content": ai_error}
        ]

    reply = updated_history[-1]["content"]
    reply_audio = generate_voice(reply, transcript, settings)
    print("VOICE AUDIO PATH:", reply_audio)

    return transcript, updated_history, updated_history, reply_audio, booking_state, None


def normalize_appointment_date(appointment_date):
    if hasattr(appointment_date, "strftime"):
        return appointment_date.strftime("%Y-%m-%d")
    text = str(appointment_date).strip()
    if "T" in text:
        text = text.split("T", 1)[0]
    if " " in text:
        text = text.split(" ", 1)[0]
    return text


def book_appointment(name, service, appointment_date, appointment_time):
    if not all([name, service, appointment_date, appointment_time]):
        return "Please fill in your name, service, date and time."

    name = name.strip()
    service = service.strip()
    appointment_date = normalize_appointment_date(appointment_date)
    appointment_time = appointment_time.strip()

    try:
        selected_date = datetime.strptime(str(appointment_date), "%Y-%m-%d").date()
        if selected_date <= datetime.now().date():
            return "Please choose a future date (YYYY-MM-DD)."

        category = next(
            (category_name for category_name, services in SERVICE_CATALOGUE.items()
             for item in services if service.lower() == item.lower()),
            None
        )
        if category is None:
            return "Please choose a service from the BolSaathi service catalogue."

        appointment_id = save_appointment(
            name, service, str(appointment_date), appointment_time, category
        )
        return (
            "Appointment booked successfully!\n\n"
            f"Appointment ID: {appointment_id}\n"
            f"Name: {name}\nCategory: {category}\nService: {service}\n"
            f"Date: {appointment_date}\nTime: {appointment_time}\n\n"
            "Please save your appointment ID."
        )
    except ValueError as e:
        return str(e)
    except Exception as e:
        print("Booking error:", e)
        return "Sorry, something went wrong while saving your appointment."

def view_appointments():
    appointments = get_appointments()

    if not appointments:
        return "No appointments found."

    result = "Saved Appointments:\n\n"

    for appointment in appointments:
        result += (
            f"ID: {appointment[0]}\n"
            f"Name: {appointment[1]}\n"
            f"Category: {appointment[7] or 'Not specified'}\n"
            f"Service: {appointment[2]}\n"
            f"Date: {appointment[3]}\n"
            f"Time: {appointment[4]}\n"
            f"Status: {appointment[5]}\n\n"
        )

    return result


def cancel_booking(appointment_id):
    if not str(appointment_id).strip():
        return "Please enter an appointment ID."

    try:
        appointment_id = int(appointment_id)
        result = cancel_appointment(appointment_id)

        if result:
            return f"Appointment ID {appointment_id} cancelled successfully."

        return "Appointment not found or already cancelled."

    except ValueError:
        return "Please enter a valid numeric appointment ID."







def _handle_booking_message_core(message, booking_state, history):

    text = message.strip()
    lower_text = text.lower()
    # Create a separate copy so Gradio can track state updates
    booking_state = booking_state.copy() if booking_state else None

    # ---------------------------------
    # 1. Handle an ongoing cancellation
    # ---------------------------------

    if booking_state and booking_state.get("task") == "cancel":

        resume_booking = booking_state.get("resume_booking")
        spoken_numbers = {
            "one": 1, "won": 1, "ek": 1, "एक": 1,
            "two": 2, "to": 2, "too": 2, "do": 2, "दो": 2,
            "three": 3, "tree": 3, "teen": 3, "तीन": 3,
            "four": 4, "for": 4, "char": 4, "चार": 4,
            "five": 5, "paanch": 5, "पांच": 5,
            "six": 6, "chhe": 6, "छह": 6,
            "seven": 7, "saat": 7, "सात": 7,
            "eight": 8, "aath": 8, "आठ": 8,
            "nine": 9, "nau": 9, "नौ": 9,
            "ten": 10, "das": 10, "दस": 10
        }

        appointment_id = None

        for word in lower_text.split():
            word = word.strip(".,!?;:")

            if word.isdigit():
                appointment_id = int(word)
                break

            if word in spoken_numbers:
                appointment_id = spoken_numbers[word]
                break

        if appointment_id is None:
            return "Please tell me your appointment ID again.", booking_state

        result = cancel_appointment(appointment_id)

        if result:
            return (
                f"Appointment ID {appointment_id} cancelled successfully.",
                resume_booking
            )

        return "Appointment not found or already cancelled. Please try another ID.", booking_state

    # ---------------------------------
    # 2. Handle an ongoing booking using AI
    # ---------------------------------


    if booking_state and booking_state.get("active"):
        ai_data = understand_booking_message(
            text,
            booking_state,
            history
        )
        if ai_data and ai_data.get("intent") == "category":
            category = ai_data.get("other_request", "")
            if category in SERVICE_CATALOGUE:
                services = SERVICE_CATALOGUE[category]
                reply = f"Here are the services available under {category}:\n\n"
                reply += ", ".join(services)
                reply += "\n\nWhich specific service would you like?"

                return reply, booking_state
        if ai_data and ai_data.get("intent") == "services":
            reply = "BolSaathi can help with these services:\n\n"
            for category, services in SERVICE_CATALOGUE.items():
                reply += f"{category}:\n" + ", ".join(services) + "\n\n"
            reply += "Which category or specific service would you like?"
            return reply, booking_state

        # Allow interruptions without losing the details of the pending booking.
        if ai_data and ai_data.get("intent") == "view":
            appointments = get_appointments()
            if not appointments:
                return "You do not have any saved appointments yet. Your current booking is still in progress.", booking_state
            reply = "Your saved appointments are:\n\n"
            for appointment in appointments:
                reply += (
                    f"ID: {appointment[0]} | {appointment[1]} | {appointment[2]}\n"
                    f"Date: {appointment[3]} | Time: {appointment[4]} | Status: {appointment[5]}\n\n"
                )
            reply += "Your current booking is still in progress."
            return reply, booking_state

        if ai_data and ai_data.get("intent") == "cancel":
            if ai_data.get("cancel_booking"):
                return "Okay, I have stopped this in-progress booking. No appointment was saved.", None
            # Start cancelling a saved appointment, but retain the current booking
            # so the user can continue it after the cancellation is handled.
            return (
                "Sure. Please tell me the ID of the saved appointment you want to cancel.",
                {"task": "cancel", "resume_booking": booking_state}
            )

        if ai_data and ai_data.get("intent") == "general":
            # A short answer may still contain the missing booking detail.
            supplied_detail = any(ai_data.get(field) for field in ["name", "service", "date", "time"])
            supplied_confirmation = ai_data.get("confirmation") in ["yes", "no"]
            if not supplied_detail and not supplied_confirmation:
                # Return control to the general assistant for a brief side question.
                return None, booking_state

        if not ai_data:
            return "Sorry, I couldn't understand that. Could you say it another way?", booking_state

        # Stop booking if requested
        if ai_data.get("cancel_booking"):
            return "Okay, your appointment booking has been cancelled.", None

        # Update only details provided by the user
        for field in ["name", "service", "date", "time"]:
            value = ai_data.get(field)

            if value:
                booking_state[field] = value

        # Ask only for missing details
        if not booking_state.get("name"):
            booking_state["step"] = "name"
            return "May I know your name?", booking_state

        if not booking_state.get("service"):
            booking_state["step"] = "service"
            return "Which service would you like? For example, Haircut, Facial, or Hair spa.", booking_state

        # Check whether the selected service is only a category
        selected_service = booking_state["service"].strip().lower()

        category_names = {
            category.lower(): category
            for category in SERVICE_CATALOGUE
        }

        if selected_service in category_names:
            category = category_names[selected_service]
            services = SERVICE_CATALOGUE[category]

            booking_state["service"] = ""

            reply = f"Great! Here are the services under {category}:\n\n"
            reply += ", ".join(services)
            reply += "\n\nWhich specific service would you like?"

            booking_state["step"] = "service"
            return reply, booking_state

        if not booking_state.get("date"):
            booking_state["step"] = "date"
            return "Which date would you prefer?", booking_state

        if not booking_state.get("time"):
            booking_state["step"] = "time"
            return "What time would you prefer?", booking_state

        # Validate the date
        try:
            selected_date = datetime.strptime(
                booking_state["date"], "%Y-%m-%d"
            ).date()

            if selected_date <= datetime.now().date():
                booking_state["date"] = ""
                booking_state["step"] = "date"
                return "Please choose a future date in YYYY-MM-DD format.", booking_state

        except ValueError:
            booking_state["date"] = ""
            booking_state["step"] = "date"
            return "Please provide the date in YYYY-MM-DD format.", booking_state

        # Ask for confirmation
        if ai_data.get("confirmation") == "no":
            return "Okay, your booking was not confirmed.", None

        if ai_data.get("confirmation") == "yes":
            try:
                category = next(
                    (
                        category_name
                        for category_name, services in SERVICE_CATALOGUE.items()
                        for service in services
                        if booking_state["service"].strip().lower() == service.lower()
                    ),
                    None
                )

                print("Detected category:", category)

                appointment_id = save_appointment(
                    booking_state["name"],
                    booking_state["service"],
                    booking_state["date"],
                    booking_state["time"],
                    category
                )

                return (
                    f"Your appointment has been saved successfully!\n"
                    f"Appointment ID: {appointment_id}\n"
                    f"Name: {booking_state['name']}\n"
                    f"Category: {category}\n"
                    f"Service: {booking_state['service']}\n"
                    f"Date: {booking_state['date']}\n"
                    f"Time: {booking_state['time']}"
                ), None

            except ValueError as e:
                return f"{e} Please choose another time.", booking_state

            except Exception as e:
                print("Booking Error:", e)
                return "Sorry, something went wrong while saving your appointment.", booking_state



        
        booking_state["step"] = "confirm"

        return (
            f"Here are your appointment details:\n"
            f"Name: {booking_state['name']}\n"
            f"Service: {booking_state['service']}\n"
            f"Date: {booking_state['date']}\n"
            f"Time: {booking_state['time']}\n\n"
            "Would you like me to confirm this appointment?"
        ), booking_state


    # ---------------------------------
    # 3. Detect what the user wants
    # ---------------------------------

    view_keywords = [
        "show my appointments",
        "show my appointment",
        "show appointments",
        "view appointments",
        "view my appointment",
        "my appointments",
        "my appointment",
        "appointment status",
        "when is my appointment",
        "when is the appointment",
        "check my booking",
        "check appointment",
        "have i booked",
        "booking details",
        "mera appointment",
        "meri appointment",
        "mera booking",
        "meri booking",
        "appointment kab hai",
        "appointments dikhao",
        "booking dikhao",
        "मेरी अपॉइंटमेंट",
        "अपॉइंटमेंट दिखाओ",
        "मेरा अपॉइंटमेंट"
    ]

    if any(word in lower_text for word in view_keywords):

        appointments = get_appointments()

        if not appointments:
            return "You don't have any appointments yet.", None

        reply = "Here are your appointments:\n\n"

        for appointment in appointments:
            reply += (
                f"ID: {appointment[0]}\n"
                f"Name: {appointment[1]}\n"
                f"Category: {appointment[7] or 'Not specified'}\n"
                f"Service: {appointment[2]}\n"
                f"Date: {appointment[3]}\n"
                f"Time: {appointment[4]}\n"
                f"Status: {appointment[5]}\n\n"
            )

        return reply, None

    # ---------------------------------
    # 4. Detect cancellation request
    # ---------------------------------

    cancel_keywords = [
        "cancel my appointment",
        "cancel appointment",
        "cancel booking",
        "cancel my booking",
        "appointment cancel",
        "booking cancel",
        "mera appointment cancel",
        "meri booking cancel",
        "appointment radd",
        "अपॉइंटमेंट रद्द",
        "बुकिंग रद्द"
    ]

    if any(word in lower_text for word in cancel_keywords):

        return (
            "Sure! Please tell me your appointment ID.",
            {"task": "cancel"}
        )

    
    
    # 5. Detect user intent using AI

    ai_data = understand_booking_message(
        text,
        None,
        history
    )

    if not ai_data:
        return None, booking_state

    intent = ai_data.get("intent", "general")
    # Detect specific categories from the user's message
    category_aliases = {
        "Healthcare": ["healthcare", "health", "medical"],
        "Salon and Beauty": ["salon", "beauty"],
        "Professional Services": ["professional services", "lawyer", "legal"],
        "Automobile": ["automobile", "car servicing", "bike servicing", "vehicle repair"],
        "Fitness and Wellness": ["fitness", "gym", "yoga", "wellness", "massage"],
        "Education": ["education", "tutoring", "career counselling"]
    }

    # Check whether the user has already mentioned a specific service
    specific_service_mentioned = any(
        service.lower() in lower_text
        for services in SERVICE_CATALOGUE.values()
        for service in services
    )

    # Show category services only when no specific service is mentioned
    if not specific_service_mentioned:
        for category, keywords in category_aliases.items():
            if any(keyword in lower_text for keyword in keywords):
                reply = f"Here are the services available under {category}:\n\n"
                reply += ", ".join(SERVICE_CATALOGUE[category])
                reply += "\n\nWould you like to book any of these services?"

                return reply, None
    # Handle general service catalogue questions
    if intent == "services":
        reply = "BolSaathi can help you book appointments for these services:\n\n"

        for category, services in SERVICE_CATALOGUE.items():
            reply += f"{category}:\n"
            reply += ", ".join(services) + "\n\n"

        return reply, None

    # Handle questions about a specific category
    if intent == "category":
        category = ai_data.get("other_request", "")

        if category in SERVICE_CATALOGUE:
            reply = f"Here are the services available under {category}:\n\n"
            reply += ", ".join(SERVICE_CATALOGUE[category])
            reply += "\n\nWould you like to book any of these services?"

            return reply, None  

    # Handle a new booking
    if intent == "book":

        new_booking_state = {
            "active": True,
            "step": "name",
            "name": "",
            "service": "",
            "date": "",
            "time": ""
        }

        for field in ["name", "service", "date", "time"]:
            value = ai_data.get(field)

            if value:
                new_booking_state[field] = value

        booking_state = new_booking_state

        if not booking_state["name"]:
            booking_state["step"] = "name"
            return "May I know your name?", booking_state

        if not booking_state["service"]:
            booking_state["step"] = "service"
            return "Which service would you like?", booking_state

        if not booking_state["date"]:
            booking_state["step"] = "date"
            return "Which date would you prefer?", booking_state

        if not booking_state["time"]:
            booking_state["step"] = "time"
            return "What time would you prefer?", booking_state

        booking_state["step"] = "confirm"

        return (
            f"Here are your appointment details:\n"
            f"Name: {booking_state['name']}\n"
            f"Service: {booking_state['service']}\n"
            f"Date: {booking_state['date']}\n"
            f"Time: {booking_state['time']}\n\n"
            "Would you like me to confirm this appointment?"
        ), booking_state

    # Handle viewing appointments
    if intent == "view":

        appointments = get_appointments()

        if not appointments:
            return "You don't have any appointments yet.", None

        reply = "Here are your appointments:\n\n"

        for appointment in appointments:
            reply += (
                f"ID: {appointment[0]}\n"
                f"Name: {appointment[1]}\n"
                f"Category: {appointment[7] or 'Not specified'}\n"
                f"Service: {appointment[2]}\n"
                f"Date: {appointment[3]}\n"
                f"Time: {appointment[4]}\n"
                f"Status: {appointment[5]}\n\n"
            )

        return reply, None

    # Handle cancellation
    if intent == "cancel":

        return (
            "Sure! Please tell me your appointment ID.",
            {"task": "cancel"}
        )



    # ---------------------------------
    # 6. Normal conversation
    # ---------------------------------

    return None, booking_state

# ---------------------------------------------------------
# Multilingual reply support for booking conversations
# ---------------------------------------------------------

def localize_booking_reply(reply, user_message):
    """
    Rewrites the booking assistant's reply in the language/style
    of the user's latest message:
      - English -> English
      - Hindi in Devanagari -> Hindi in Devanagari
      - Hinglish in Roman letters -> Hinglish in Roman letters
    Appointment facts, IDs, dates, times and service names are preserved.
    """

    if not reply or not client:
        return reply

    try:
        prompt = """
You are the multilingual response writer for BolSaathi AI.

Rewrite the assistant reply in the same language and writing style
as the USER'S LATEST MESSAGE.

Follow these rules strictly:
1. If the latest message is English, write the reply in natural English.
2. If the latest message is Hindi written in Devanagari, write the reply
   completely in natural Hindi using Devanagari script.
3. If the latest message is Hinglish (Hindi written using English/Roman
   letters, often mixed with English), write natural Hinglish using
   English/Roman letters. Do NOT convert it into Devanagari.
4. For Hinglish, use familiar conversational wording such as
   "Aapka appointment", "kaunsi date", "kis time", "book ho gaya hai".
   Do not write a mostly-English sentence and do not translate it into
   pure Hindi.
5. Detect the language from the latest user message only. Do not let
   previous conversation messages change the language choice.
6. Preserve all factual information exactly: names, appointment IDs,
   service names, category names, dates, times and booking status.
7. Do not add, remove, guess or change any appointment information.
8. Preserve useful line breaks and the overall structure.
9. Return ONLY the rewritten assistant reply. Do not add explanations,
   quotation marks or markdown code fences.
"""

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": (
                        "USER'S LATEST MESSAGE:\n"
                        f"{user_message}\n\n"
                        "ASSISTANT REPLY TO REWRITE:\n"
                        f"{reply}"
                    )
                }
            ],
            temperature=0.2,
            max_completion_tokens=500,
            reasoning_effort="low"
        )

        localized_reply = response.choices[0].message.content

        if localized_reply and localized_reply.strip():
            return localized_reply.strip()

        return reply

    except Exception as e:
        print("Booking reply language error:", e)
        return reply


def preferred_language_message(user_message, settings):
    """Keep Auto on the user's own words. A saved language overrides that choice."""
    language = normalize_settings(settings)["language"]
    if language == "Hindi":
        return "यह संदेश हिंदी में है। जवाब देवनागरी हिंदी में लिखें।"
    if language == "English":
        return "This message is in English. Reply in English."
    if language == "Hinglish":
        return "Yeh message Hinglish mein hai. Reply Roman Hinglish mein likho."
    return user_message


def handle_booking_message(message, booking_state, history, settings=None):
    """
    Public booking handler.
    Runs the existing booking logic, then localizes its reply.
    """

    reply, updated_booking_state = _handle_booking_message_core(
        message,
        booking_state,
        history
    )

    if reply:
        reply = localize_booking_reply(
            reply,
            preferred_language_message(message, settings)
        )

    return reply, updated_booking_state

    








# 5. Create the BolSaathi web application


CUSTOM_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
/* ==================================================
   BOLSAATHI AI — CONSISTENT LIGHT PURPLE THEME
   ================================================== */

/* 1. GLOBAL COLOURS */
:root,
.gradio-container {
    --bs-ink: #302442;
    --bs-muted: #756987;
    --bs-purple: #8950C8;
    --bs-purple-dark: #68369D;
    --bs-lilac: #F3ECF9;
    --bs-white: #FFFFFF;
    --bs-border: #E2D5EF;

    --body-background-fill: #F5F0FA !important;
    --body-text-color: #302442 !important;
    --block-background-fill: #FFFFFF !important;
    --block-label-background-fill: #FFFFFF !important;
    --block-label-text-color: #49365F !important;
    --input-background-fill: #FFFFFF !important;
    --input-background-fill-hover: #FFFFFF !important;
    --input-border-color: #D9C8E9 !important;
    --input-placeholder-color: #81758F !important;
    --button-primary-background-fill: #8950C8 !important;
    --button-primary-background-fill-hover: #7541B1 !important;
    --button-primary-text-color: #FFFFFF !important;
    --button-secondary-background-fill: #F3ECF9 !important;
    --button-secondary-text-color: #49365F !important;
}

body {
    background: #F5F0FA !important;
    color: #302442 !important;
    font-family: 'DM Sans', sans-serif !important;
}

.gradio-container {
    max-width: 1600px !important;
    margin: auto !important;
    padding: 22px clamp(12px, 2.5vw, 38px) 34px !important;
    background:
        radial-gradient(ellipse at 8% 8%, rgba(188,157,235,.35), transparent 34%),
        radial-gradient(ellipse at 90% 14%, rgba(168,206,245,.38), transparent 32%),
        linear-gradient(135deg, #F1EAF8, #EAF0FA 55%, #F4ECF8) !important;
    color: #302442 !important;
}

footer {
    display: none !important;
}

/* 2. HEADER */
#app-frame {
    max-width: 1480px;
    margin: 0 auto;
}

#topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    padding: 13px 20px;
    margin-bottom: 18px;
    border: 1px solid #FFFFFF;
    border-radius: 22px;
    background: rgba(255,255,255,.85);
    box-shadow: 0 8px 25px rgba(82,70,130,.08);
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    color: #38264D !important;
    font-family: Manrope, sans-serif;
    font-weight: 800;
    font-size: 22px;
}

.brand small {
    display: block;
    color: #756987 !important;
    font: 500 11px 'DM Sans', sans-serif;
}

.brand-mark {
    display: grid;
    place-items: center;
    width: 42px;
    height: 42px;
    border-radius: 15px;
    color: #FFFFFF !important;
    background: linear-gradient(145deg, #C18BEA, #8752C4);
}

.top-pill {
    padding: 10px 17px;
    border-radius: 30px;
    color: #FFFFFF !important;
    background: linear-gradient(120deg, #C18BEA, #8752C4);
    font-size: 13px;
}

#intro {
    padding: 12px 4px 22px;
}

#intro h1 {
    color: #302442 !important;
    font: 800 clamp(26px,3vw,38px) Manrope, sans-serif;
    margin: 0 0 7px;
}

#intro p {
    color: #756987 !important;
}

/* 3. MAIN PANELS */
#dashboard-row {
    gap: 18px !important;
    align-items: stretch !important;
}

#sidebar,
#center-panel,
#voice-panel,
#management {
    background: #FFFFFF !important;
    color: #302442 !important;
    border: 1px solid #E2D5EF !important;
    border-radius: 22px !important;
    box-shadow: 0 8px 25px rgba(80,50,110,.07) !important;
}

#sidebar {
    padding: 20px 14px !important;
    min-height: 660px;
}

#center-panel,
#voice-panel {
    padding: 20px !important;
    min-height: 660px;
}

.panel-kicker,
.side-heading {
    color: #8950B5 !important;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.1px;
}

.panel-title {
    color: #302442 !important;
    font: 750 21px Manrope, sans-serif;
    margin: 5px 0 7px;
}

.panel-subtitle,
.side-note {
    color: #756987 !important;
    font-size: 12px;
    line-height: 1.6;
}

/* 4. SIDEBAR ITEMS */
.side-link {
    padding: 11px 12px;
    margin: 5px 0;
    border-radius: 12px;
    background: #F5EFFA !important;
    color: #49365F !important;
    font-size: 13px;
    font-weight: 600;
}

.side-link.active {
    background: #E9DDF5 !important;
    color: #61358D !important;
}

/* 6. CHAT WINDOW — NO DARK BACKGROUND */
#chat-panel,
#chat-panel > div,
#chat-panel .wrap,
#chat-panel .bubble-wrap,
#chat-panel [data-testid="chatbot"] {
    background: #FFFFFF !important;
    color: #302442 !important;
    border-color: #E2D5EF !important;
    box-shadow: none !important;
}

#chat-panel {
    border: 1px solid #E2D5EF !important;
    border-radius: 18px !important;
    overflow: auto !important;
}

#chat-panel .message,
#chat-panel .message-wrap {
    color: #302442 !important;
    border-radius: 15px !important;
}

#chat-panel p,
#chat-panel span,
#chat-panel li,
#chat-panel strong,
#chat-panel .prose {
    color: #302442 !important;
    line-height: 1.6 !important;
    overflow-wrap: anywhere !important;
}

/* 7. TEXT INPUTS — WHITE SURFACE, DARK TEXT */
#text-entry,
#text-entry > div,
#text-entry .wrap,
#text-entry .container {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.gradio-container textarea,
.gradio-container input,
.gradio-container select,
.gradio-container [role="combobox"] {
    background: #FFFFFF !important;
    color: #302442 !important;
    border: 1px solid #D9C8E9 !important;
    border-radius: 13px !important;
    opacity: 1 !important;
}

#text-entry textarea {
    box-sizing: border-box !important;
    width: 100% !important;
    min-height: 100px !important;
    padding: 17px 20px !important;
    background: #FFFFFF !important;
    color: #302442 !important;
    border: 1.5px solid #CDB5E3 !important;
    border-radius: 16px !important;
    font-size: 16px !important;
    line-height: 1.5 !important;
}

.gradio-container textarea::placeholder,
.gradio-container input::placeholder {
    color: #81758F !important;
    opacity: 1 !important;
}

.gradio-container textarea:focus,
.gradio-container input:focus {
    border-color: #8950C8 !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(137,80,200,.13) !important;
}

/* 8. LABELS AND FORM TEXT */
.gradio-container label,
.gradio-container label span,
.gradio-container .wrap label,
.gradio-container .form,
.gradio-container .info {
    color: #49365F !important;
}

.gradio-container p,
.gradio-container h1,
.gradio-container h2,
.gradio-container h3 {
    color: #302442;
}

/* 9. BUTTONS */
.gradio-container button {
    color: #49365F !important;
    border-radius: 13px !important;
    transition: transform .18s ease, box-shadow .18s ease;
}

.gradio-container button:hover {
    transform: translateY(-1px);
}

.gradio-container button.primary,
.gradio-container button.primary-button {
    background: linear-gradient(120deg, #B58BDB, #8754B8) !important;
    color: #FFFFFF !important;
    border: none !important;
}

.gradio-container button.secondary {
    background: #F3ECF9 !important;
    color: #49365F !important;
    border: 1px solid #E2D5EF !important;
}

/* 10. TABS */
.gradio-container button[role="tab"] {
    background: #F3ECF9 !important;
    color: #49365F !important;
    border: 1px solid #E2D5EF !important;
}

.gradio-container button[role="tab"][aria-selected="true"] {
    background: #8950C8 !important;
    color: #FFFFFF !important;
}

/* 11. SERVICES — SINGLE OUTER BORDER */
.service-accordion {
    background: #FFFFFF !important;
    border: 1px solid #E2D5EF !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    margin: 10px 0 !important;
    box-shadow: 0 3px 10px rgba(80,50,110,.05) !important;
}

/* Remove borders from nested accordion wrappers */
.service-accordion > div,
.service-accordion .wrap,
.service-accordion .label-wrap,
.service-accordion .panel,
.service-accordion .content {
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

/* Category heading */
.service-accordion > button,
.service-accordion button {
    width: 100% !important;
    background: #F0E7F8 !important;
    color: #39264F !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 15px 18px !important;
    min-height: 52px !important;
    font-weight: 700 !important;
}

.service-accordion button span,
.service-accordion button svg {
    color: #39264F !important;
    fill: #39264F !important;
}

/* Expanded category contents */
.service-accordion .panel,
.service-accordion .content,
.service-accordion .prose {
    background: #FFFFFF !important;
    color: #40334F !important;
    padding: 12px 18px !important;
}

.service-accordion .panel p,
.service-accordion .panel li,
.service-accordion .content p,
.service-accordion .content li,
.service-accordion .prose,
.service-accordion .prose li {
    color: #40334F !important;
    line-height: 1.9 !important;
}

/* 12. VOICE PANEL */
#mic-input {
    background: #FFFFFF !important;
    color: #302442 !important;
    border: 1px solid #E2D5EF !important;
    border-radius: 17px !important;
    padding: 10px !important;
}

#mic-input button {
    background: #EDE3F8 !important;
    color: #49335F !important;
    border: 1px solid #D7C3E9 !important;
}

#voice-status {
    color: #8053A8 !important;
}

.voice-caption {
    color: #4A3A68 !important;
    font: 750 19px Manrope, sans-serif;
}

.voice-help,
#voice-tip {
    color: #756987 !important;
    font-size: 11px;
    line-height: 1.5;
}

/* Keep the assistant's audio player available */
#reply-audio {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    opacity: 0 !important;
    overflow: hidden !important;
    pointer-events: none !important;
}

/* 13. APPOINTMENT WORKSPACE */
#management {
    margin-top: 20px;
    padding: 18px !important;
}

#management h2,
#management p {
    color: #302442 !important;
}

/* 14. RESPONSIVE LAYOUT */
@media (max-width: 1050px) {
    #sidebar,
    #center-panel,
    #voice-panel {
        min-height: unset !important;
    }
}

@media (max-width: 700px) {
    .gradio-container {
        padding: 10px !important;
    }

    #topbar {
        padding: 10px 13px;
    }

    .brand {
        font-size: 18px;
    }

    #sidebar {
        display: none !important;
    }

    #center-panel,
    #voice-panel {
        padding: 13px !important;
    }

    #text-entry textarea {
        min-height: 90px !important;
    }

    #quick-grid {
        grid-template-columns: 1fr 1fr;
    }

    .service-accordion button {
        padding: 13px !important;
    }
}

/* =========================================
   FINAL CHATBOX READABILITY FIX
   ========================================= */

/* Main chat container */
#chat-panel,
#chat-panel > div,
#chat-panel .wrap,
#chat-panel [data-testid="chatbot"] {
    background: #FFFFFF !important;
    color: #302442 !important;
    border: 1px solid #E2D5EF !important;
}

/* Individual chat messages */
#chat-panel .message,
#chat-panel .message-wrap,
#chat-panel [class*="message"] {
    background: #F7F3FB !important;
    color: #302442 !important;
    border-color: #E2D5EF !important;
}

/* All text inside chat messages */
#chat-panel p,
#chat-panel span,
#chat-panel div,
#chat-panel strong,
#chat-panel li,
#chat-panel markdown {
    color: #302442 !important;
}

/* Chatbox scrollbar and inner surfaces */
#chat-panel textarea,
#chat-panel pre,
#chat-panel code {
    background: #FFFFFF !important;
    color: #302442 !important;
}

/* Remove dark backgrounds from message wrappers */
#chat-panel .message *,
#chat-panel .message-wrap * {
    color: #302442 !important;
}


/* FUNCTIONAL SIDEBAR LINKS */

#sidebar a.side-link {
    display: block !important;
    text-decoration: none !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
}

#sidebar a.side-link:hover {
    background: #E9DDF5 !important;
    color: #61358D !important;
    transform: translateX(3px);
}

/* =========================================
   BOLSAATHI - FULL WIDTH LAYOUT
   ========================================= */

html,
body {
    width: 100% !important;
    min-height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    background: linear-gradient(120deg, #E8DDF5, #DCEBFA) !important;
}

.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    min-height: 100vh !important;
    margin: 0 !important;
    padding: 24px 3% !important;
    box-sizing: border-box !important;
    background: linear-gradient(120deg, #E8DDF5, #DCEBFA) !important;
}

#dashboard-row {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 auto !important;
    gap: 20px !important;
    align-items: stretch !important;
}

/* Wider sidebar */
#sidebar {
    min-width: 250px !important;
    padding: 24px 18px !important;
}

/* Chat panel uses remaining space */
#center-panel {
    min-width: 0 !important;
    flex: 1 1 0 !important;
    padding: 24px !important;
}

/* =========================================
   LIGHT CHAT INPUT DESIGN
   ========================================= */

#chat-composer {
    display: flex !important;
    align-items: stretch !important;
    gap: 12px !important;
    padding: 12px !important;
    background: #F5EFFB !important;
    border: 1px solid #E2D5EF !important;
    border-radius: 20px !important;
    box-shadow: 0 4px 14px rgba(80,50,110,.06) !important;
}

/* Remove dark wrapper surfaces */
#text-entry,
#text-entry > div,
#text-entry .container,
#text-entry .input-container,
#text-entry .wrap {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* Actual textbox */
#text-entry textarea {
    width: 100% !important;
    min-height: 64px !important;
    max-height: 130px !important;
    box-sizing: border-box !important;
    padding: 18px 20px !important;
    background: #FFFFFF !important;
    color: #302442 !important;
    border: 1px solid #DCCAEF !important;
    border-radius: 15px !important;
    font-family: Manrope, sans-serif !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
    resize: vertical !important;
}

#text-entry textarea::placeholder {
    color: #92849F !important;
    opacity: 1 !important;
}

#text-entry textarea:focus {
    background: #FFFFFF !important;
    border: 1.5px solid #9561C4 !important;
    box-shadow: 0 0 0 3px rgba(149,97,196,.12) !important;
    outline: none !important;
}

/* Responsive adjustments */
@media (max-width: 800px) {
    .gradio-container {
        padding: 12px !important;
    }

    #sidebar {
        min-width: 190px !important;
    }

    #center-panel {
        padding: 14px !important;
    }
}



/* SIDEBAR NAVIGATION BUTTONS */

#sidebar button {
    width: 100% !important;
    min-height: 48px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 13px !important;
    margin: 5px 0 !important;
    font-weight: 600 !important;
    background: #F3ECF9 !important;
    color: #49335F !important;
    border: 1px solid #E2D5EF !important;
}

#sidebar button.primary {
    background: #8950C8 !important;
    color: #FFFFFF !important;
    border: none !important;
}

/* Main appointment sections */
#management {
    background: #FFFFFF !important;
    border: 1px solid #E2D5EF !important;
    border-radius: 20px !important;
    padding: 22px !important;
    color: #302442 !important;
}

/* SIDEBAR NAVIGATION BUTTONS */

#sidebar button {
    width: 100% !important;
    min-height: 48px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 13px !important;
    margin: 5px 0 !important;
    font-weight: 600 !important;
    background: #F3ECF9 !important;
    color: #49335F !important;
    border: 1px solid #E2D5EF !important;
}

#sidebar button.primary {
    background: #8950C8 !important;
    color: #FFFFFF !important;
    border: none !important;
}

/* APPOINTMENT SECTION STYLING */

#management {
    background: #FFFFFF !important;
    border: 1px solid #E2D5EF !important;
    border-radius: 20px !important;
    padding: 22px !important;
    color: #302442 !important;
}

#book-section,
#view-section,
#cancel-section,
#services-section {
    scroll-margin-top: 25px !important;
    width: 100% !important;
}


/* CHAT INPUT — REMOVE DARK NAVY BACKGROUND */

#text-entry,
#text-entry > div,
#text-entry .wrap,
#text-entry .container,
#text-entry [data-testid="textbox"] {
    background: transparent !important;
    color: #302442 !important;
    border-color: transparent !important;
    box-shadow: none !important;
}

/* Keep the actual textbox white and readable */
#text-entry textarea {
    background: #FFFFFF !important;
    color: #302442 !important;
    border: 1.5px solid #CDB5E3 !important;
    border-radius: 16px !important;
    padding: 17px 20px !important;
    font-size: 16px !important;
}

/* Textbox label */
#text-entry label {
    background: transparent !important;
    color: #49365F !important;
}

/* Sidebar and chat proportions */
#dashboard-row {
    display: flex !important;
    width: 100% !important;
    gap: 20px !important;
}

#sidebar {
    flex: 0 0 20% !important;
    width: 20% !important;
    min-width: 190px !important;
    max-width: 260px !important;
}

#center-panel {
    flex: 1 1 80% !important;
    width: 80% !important;
    min-width: 0 !important;
}


/* ===================================
   BOLSAATHI NEW PURPLE DASHBOARD
   =================================== */

.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding: 20px 2.5% !important;
    background: linear-gradient(120deg, #F0E7FC, #E4EEFC, #F5EAFB) !important;
}

/* Main layout */
#dashboard-row {
    display: flex !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
    gap: 18px !important;
    width: 100% !important;
}

/* Sidebar */
#sidebar {
    flex: 0 0 20% !important;
    width: 20% !important;
    min-width: 190px !important;
    max-width: 270px !important;
    background: #FFFFFF !important;
    border: 1px solid #E5D6F6 !important;
    border-radius: 22px !important;
    padding: 22px 16px !important;
    box-shadow: 0 8px 24px rgba(85, 49, 125, .07) !important;
}

/* Main chat panel */
#center-panel {
    flex: 1 1 0 !important;
    width: auto !important;
    min-width: 0 !important;
    background: #FFFFFF !important;
    border: 1px solid #E5D6F6 !important;
    border-radius: 22px !important;
    padding: 24px !important;
    box-shadow: 0 8px 24px rgba(85, 49, 125, .07) !important;
}

/* Assistant headings */
.panel-kicker {
    color: #8950C8 !important;
    font-size: 13px !important;
    font-weight: 800 !important;
    letter-spacing: 1px !important;
}

.panel-title {
    color: #302044 !important;
    font-size: 27px !important;
    font-weight: 800 !important;
    margin: 8px 0 !important;
}

.panel-subtitle {
    color: #80728F !important;
    font-size: 15px !important;
}

/* Welcome card */
#welcome-card {
    min-height: 270px;
    margin: 20px 0 14px;
    padding: 35px 20px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    border-radius: 22px;
    border: 1px solid #E3D0FA;
    background: linear-gradient(135deg, #F8F3FF, #F1F4FF);
}

.welcome-orb {
    width: 88px;
    height: 88px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 50%;
    background: linear-gradient(135deg, #B98BEA, #8143C4);
    color: white;
    font-size: 43px;
    margin-bottom: 20px;
    box-shadow: 0 8px 22px rgba(137, 80, 200, .22);
}

.welcome-title {
    color: #302044;
    font-size: 23px;
    font-weight: 800;
}

.welcome-subtitle {
    color: #65547E;
    font-size: 16px;
    margin-top: 9px;
}

.welcome-languages {
    color: #9873B7;
    font-size: 12px;
    margin-top: 17px;
}

/* Chat history */
#chat-panel {
    background: #FFFFFF !important;
    border: 1px solid #E5D6F6 !important;
    border-radius: 18px !important;
}

/* Message composer */
#chat-composer {
    display: flex !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 10px !important;
    width: 100% !important;
    padding: 9px !important;
    margin-top: 12px !important;
    border: 1.5px solid #C9A5F1 !important;
    border-radius: 22px !important;
    background: #FFFFFF !important;
    box-shadow: 0 4px 15px rgba(137, 80, 200, .09) !important;
}

/* Text input */
#text-entry {
    flex: 1 1 auto !important;
    min-width: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

#text-entry textarea {
    min-height: 45px !important;
    max-height: 65px !important;
    padding: 10px 16px !important;
    border: none !important;
    border-radius: 15px !important;
    background: #FFFFFF !important;
    color: #302044 !important;
    font-size: 15px !important;
    box-shadow: none !important;
}

#text-entry textarea::placeholder {
    color: #9689A6 !important;
    opacity: 1 !important;
}

/* Microphone component - keep recording controls usable */
#mic-input {
    min-width: 90px !important;
    max-width: 125px !important;
    background: #F2E7FC !important;
    border: 1px solid #DDC8F3 !important;
    border-radius: 16px !important;
    padding: 5px !important;
}

#mic-input button {
    background: #E8D7FA !important;
    color: #7137A8 !important;
    border-radius: 12px !important;
}

/* Send button */
#chat-composer button.primary,
#chat-composer .primary-button {
    min-height: 55px !important;
    border-radius: 15px !important;
    background: linear-gradient(120deg, #A45DE0, #7137B5) !important;
    color: white !important;
    font-weight: 800 !important;
}

/* Clear button */
#center-panel button.secondary {
    background: #F4ECFB !important;
    color: #593A78 !important;
    border: 1px solid #E4D5F1 !important;
}

/* Responsive layout */
@media (max-width: 850px) {
    #dashboard-row {
        flex-wrap: wrap !important;
    }

    #sidebar {
        flex: 1 1 100% !important;
        width: 100% !important;
        max-width: none !important;
        min-height: unset !important;
    }

    #center-panel {
        flex: 1 1 100% !important;
        width: 100% !important;
    }
}

@media (max-width: 550px) {
    .gradio-container {
        padding: 10px !important;
    }

    #center-panel {
        padding: 14px !important;
    }

    #chat-composer {
        flex-wrap: wrap !important;
    }

    #mic-input {
        min-width: 90px !important;
    }
}


/* GREETING AND CHAT SHOULD LOOK LIKE ONE PANEL */

#welcome-card {
    display: none !important;
}

.welcome-heading {
    background: transparent !important;
    border: none !important;
    padding: 18px 8px 12px !important;
    margin: 8px 0 !important;
}

.welcome-title {
    color: #302044 !important;
    font-size: 23px !important;
    font-weight: 800 !important;
}

.welcome-subtitle {
    color: #80728F !important;
    font-size: 14px !important;
    margin-top: 7px !important;
}

.welcome-languages {
    color: #9873B7 !important;
    font-size: 12px !important;
    margin-top: 10px !important;
}

/* CHAT HISTORY: NO SECOND OUTER CARD */

#chat-panel {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 0 !important;
}


/* CHAT COMPOSER — LIGHT PURPLE AND WHITE */

#chat-composer {
    display: flex !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 10px !important;
    width: 100% !important;
    margin-top: 12px !important;
    padding: 10px !important;
    background: #FFFFFF !important;
    border: 1.5px solid #C9A5F1 !important;
    border-radius: 18px !important;
    box-shadow: 0 4px 15px rgba(137, 80, 200, .08) !important;
}


/* =====================================
   FINAL FIX: CHAT INPUT AND MICROPHONE
   ===================================== */

/* Composer: two columns with 70/30 proportions */
#chat-composer {
    display: grid !important;
    grid-template-columns: minmax(0, 7fr) minmax(145px, 3fr) !important;
    align-items: center !important;
    gap: 12px !important;
    width: 100% !important;
    padding: 10px !important;
    margin-top: 14px !important;
    background: #FFFFFF !important;
    border: 1.5px solid #D8C1EF !important;
    border-radius: 18px !important;
    box-shadow: 0 4px 15px rgba(100, 60, 140, .07) !important;
}

/* Remove Gradio's dark wrapper backgrounds */
#chat-composer > div,
#text-entry,
#text-entry > div,
#text-entry .container,
#text-entry .wrap,
#text-entry .input-container,
#text-entry [data-testid="textbox"] {
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    border: none !important;
    box-shadow: none !important;
    min-width: 0 !important;
}

/* Make the writing area fill its entire column */
#text-entry {
    width: 100% !important;
    min-width: 0 !important;
}

#text-entry textarea {
    display: block !important;
    box-sizing: border-box !important;
    width: 100% !important;
    min-width: 0 !important;
    min-height: 68px !important;
    padding: 17px 20px !important;
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    color: #302044 !important;
    border: 1px solid #E5D6F3 !important;
    border-radius: 14px !important;
    box-shadow: none !important;
    font-size: 15px !important;
    line-height: 1.5 !important;
    resize: vertical !important;
}

#text-entry textarea::placeholder {
    color: #9588A3 !important;
    opacity: 1 !important;
}

/* Remove dark background on focus too */
#text-entry textarea:focus,
#text-entry textarea:active {
    background: #FFFFFF !important;
    color: #302044 !important;
    border-color: #A875D1 !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(137, 80, 200, .10) !important;
}

/* Microphone occupies approximately 30% */
#mic-input {
    width: 100% !important;
    min-width: 0 !important;
    max-width: none !important;
    background: #F3EAFB !important;
    border: 1px solid #DCC8F0 !important;
    border-radius: 15px !important;
    padding: 9px !important;
    box-shadow: none !important;
}

#mic-input > div,
#mic-input .wrap {
    background: #F3EAFB !important;
    border-radius: 12px !important;
}

#mic-input button {
    background: #E8D7FA !important;
    color: #7137A8 !important;
    border: 1px solid #D7C3E9 !important;
    border-radius: 12px !important;
}

/* Send and Clear remain on one line */
#chat-actions {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 12px !important;
    width: 100% !important;
}

#chat-actions > div {
    flex: 1 1 50% !important;
    min-width: 0 !important;
}

/* Mobile layout */
@media (max-width: 550px) {
    #chat-composer {
        grid-template-columns: minmax(0, 65fr) minmax(100px, 35fr) !important;
        gap: 6px !important;
        padding: 6px !important;
    }

    #text-entry textarea {
        padding: 12px !important;
        font-size: 13px !important;
    }
}


/* SECOND ROW: SEND AND CLEAR */

#chat-actions {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 12px !important;
    width: 100% !important;
    margin-top: 10px !important;
}

#chat-actions button {
    flex: 1 1 50% !important;
    min-height: 48px !important;
    border-radius: 14px !important;
}

/* MOBILE */

@media (max-width: 550px) {
    #chat-composer {
        gap: 5px !important;
        padding: 6px !important;
    }

    #mic-input {
        flex-basis: 90px !important;
        min-width: 85px !important;
    }

    .welcome-title {
        font-size: 19px !important;
    }
}





"""


ALL_SERVICES = [service for services in SERVICE_CATALOGUE.values() for service in services]

with gr.Blocks(
    title="BolSaathi AI | Your voice-first appointment companion",
    theme=gr.themes.Soft(
        primary_hue=gr.themes.colors.purple,
        secondary_hue=gr.themes.colors.pink,
        neutral_hue=gr.themes.colors.slate
    ),
    css=CUSTOM_CSS
) as demo:
    history = gr.State([])
    booking_state = gr.State(None)
    settings_state = gr.State(load_settings())

    gr.HTML("""
    <div id="app-frame">
      <div id="topbar">
        <div class="brand">
          <div class="brand-mark">✦</div>
          <div>BolSaathi AI<small>YOUR VOICE. YOUR LANGUAGE.</small></div>
        </div>
        <div class="top-pill">✧ Your personal appointment assistant</div>
      </div>
      <div id="intro">
        <h1>Good day! How may I assist you today?</h1>
        <p>Speak freely in Hindi, English or Hinglish. Let’s get things done, together.</p>
      </div>
    </div>
    """)

    
    with gr.Row(elem_id="dashboard-row"):

        # LEFT SIDEBAR
        with gr.Column(scale=2, min_width=190, elem_id="sidebar"):

            gr.Markdown("### ✦ BolSaathi AI")
            gr.Markdown("**APPOINTMENT MANAGEMENT**")

            nav_book = gr.Button(
                "＋  Book Appointment",
                variant="primary"
            )

            nav_view = gr.Button(
                "▤  View Appointments",
                variant="secondary"
            )

            nav_cancel = gr.Button(
                "↺  Cancel Appointment",
                variant="secondary"
            )

            nav_services = gr.Button(
                "⌕  Explore Services",
                variant="secondary"
            )

            gr.Markdown("---")

            gr.Markdown(
                "Your multilingual appointment assistant. "
                "Book and manage appointments easily."
            )

            gr.Markdown("---")

            gr.Markdown(
                "<div class='side-note'>✦ &nbsp; Made to make everyday tasks simpler.</div>"
            )

        # MAIN CHAT AREA
        with gr.Column(scale=10, min_width=0, elem_id="center-panel"):

            gr.HTML("""
                <div class="panel-kicker">YOUR ASSISTANT</div>
                <div class="panel-title">Let's talk, naturally.</div>
                <div class="panel-subtitle">
                    Ready to begin? Ask a question or start a booking.
                </div>
            """)

            

            # CHAT HISTORY
            chatbot = gr.Chatbot(
                label=None,
                height=480,
                elem_id="chat-panel",
                show_label=False
            )

            # FIRST ROW: TEXT INPUT + MICROPHONE
            with gr.Row(elem_id="chat-composer"):

                text_input = gr.Textbox(
                    label=None,
                    placeholder="Ask anything... e.g. Mujhe kal haircut book karna hai",
                    lines=1,
                    max_lines=3,
                    scale=10,
                    show_label=False,
                    elem_id="text-entry"
                )

                audio_input = gr.Audio(
                    sources=["microphone"],
                    type="filepath",
                    label=None,
                    show_label=False,
                    scale=2,
                    elem_id="mic-input"
                )

            # SECOND ROW: SEND + CLEAR
            with gr.Row(elem_id="chat-actions"):

                send_button = gr.Button(
                    "➤ Send message",
                    variant="primary",
                    scale=1,
                    elem_classes=["primary-button"]
                )

                clear_button = gr.Button(
                    "⌫ Clear",
                    variant="secondary",
                    scale=1
                )

            transcript_output = gr.Textbox(
                visible=False,
                elem_id="transcript-box"
            )

            audio_output = gr.Audio(
                label="BolSaathi Reply",
                autoplay=True,
                elem_id="reply-audio"
            )


    audio_input.stop_recording(
        fn=voice_assistant,
        inputs=[audio_input, history, booking_state,settings_state],
        outputs=[transcript_output, chatbot, history, audio_output, booking_state, audio_input]
    )
    send_button.click(
        fn=text_assistant,
        inputs=[text_input, history, booking_state,settings_state],
        outputs=[chatbot, history, text_input, audio_output, booking_state]
    )
    text_input.submit(
        fn=text_assistant,
        inputs=[text_input, history, booking_state,settings_state],
        outputs=[chatbot, history, text_input, audio_output, booking_state]
    )
    clear_button.click(
        fn=lambda: ([], None, [], None, None),
        inputs=[],
        outputs=[chatbot, audio_output, history, transcript_output, booking_state]
    )

    with gr.Column(elem_id="management"):

        # BOOK APPOINTMENT
        with gr.Column(visible=False, elem_id="book-section") as book_section:
            gr.Markdown("## ＋ Book Appointment")
            gr.Markdown("Enter your details to create a new appointment.")

            with gr.Row():
                with gr.Column():
                    name_input = gr.Textbox(
                        label="Your name",
                        placeholder="Enter your name"
                    )
                    service_input = gr.Dropdown(
                        choices=ALL_SERVICES,
                        label="Choose a service",
                        value=None,
                        allow_custom_value=False
                    )

                with gr.Column():
                    date_input = gr.Textbox(
                        label="Appointment date",
                        placeholder="YYYY-MM-DD"
                    )
                    time_input = gr.Textbox(
                        label="Preferred time",
                        placeholder="Example: 11:00 AM"
                    )

            booking_button = gr.Button(
                "Confirm Appointment",
                variant="primary"
            )
            booking_output = gr.Textbox(
                label="Booking result",
                lines=6,
                interactive=False
            )

            booking_button.click(
                fn=book_appointment,
                inputs=[name_input, service_input, date_input, time_input],
                outputs=booking_output
            )

        # VIEW APPOINTMENTS
        with gr.Column(visible=False, elem_id="view-section") as view_section:
            gr.Markdown("## ▤ View Appointments")

            view_button = gr.Button(
                "Refresh Appointments",
                variant="primary"
            )
            appointments_output = gr.Textbox(
                label="Saved appointments",
                lines=12,
                interactive=False
            )

            view_button.click(
                fn=view_appointments,
                inputs=[],
                outputs=appointments_output
            )

        # CANCEL APPOINTMENT
        with gr.Column(visible=False, elem_id="cancel-section") as cancel_section:
            gr.Markdown("## ↺ Cancel Appointment")

            gr.Markdown(
                "Enter the appointment ID shown when your booking was confirmed."
            )

            appointment_id_input = gr.Textbox(
                label="Appointment ID",
                placeholder="For example: 1"
            )

            cancel_button = gr.Button(
                "Cancel Appointment",
                variant="stop"
            )
            cancel_output = gr.Textbox(
                label="Cancellation status",
                interactive=False
            )

            cancel_button.click(
                fn=cancel_booking,
                inputs=appointment_id_input,
                outputs=cancel_output
            )

        # EXPLORE SERVICES
        with gr.Column(visible=False, elem_id="services-section") as services_section:
            gr.Markdown("## ⌕ Explore Services")
            gr.Markdown(
                "Choose a category to see the services supported by BolSaathi."
            )

            for category, services in SERVICE_CATALOGUE.items():
                with gr.Accordion(
                    category,
                    open=False,
                    elem_classes=["service-accordion"]
                ):
                    gr.Markdown(" • " + "\n • ".join(services))

    
    # SIDEBAR NAVIGATION

    nav_book.click(
        fn=lambda: (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False)
        ),
        inputs=[],
        outputs=[
            book_section,
            view_section,
            cancel_section,
            services_section
        ]
    ).then(
        fn=None,
        inputs=None,
        outputs=None,
        js="() => document.getElementById('book-section').scrollIntoView({behavior: 'smooth', block: 'start'})"
    )

    nav_view.click(
        fn=lambda: (
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False)
        ),
        inputs=[],
        outputs=[
            book_section,
            view_section,
            cancel_section,
            services_section
        ]
    ).then(
        fn=None,
        inputs=None,
        outputs=None,
        js="() => document.getElementById('view-section').scrollIntoView({behavior: 'smooth', block: 'start'})"
    )

    nav_cancel.click(
        fn=lambda: (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False)
        ),
        inputs=[],
        outputs=[
            book_section,
            view_section,
            cancel_section,
            services_section
        ]
    ).then(
        fn=None,
        inputs=None,
        outputs=None,
        js="() => document.getElementById('cancel-section').scrollIntoView({behavior: 'smooth', block: 'start'})"
    )

    nav_services.click(
        fn=lambda: (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True)
        ),
        inputs=[],
        outputs=[
            book_section,
            view_section,
            cancel_section,
            services_section
        ]
    ).then(
        fn=None,
        inputs=None,
        outputs=None,
        js="() => document.getElementById('services-section').scrollIntoView({behavior: 'smooth', block: 'start'})"
    )


    
    gr.HTML("""
      <div style="text-align:center;color:#827b98;font-size:12px;padding:22px 8px 5px;">
        BolSaathi AI · Voice-first multilingual appointment assistant · Hindi | English | Hinglish
      </div>
    """)


if __name__ == "__main__":
    if not API_KEY:
        print("WARNING: GROQ_API_KEY is missing. Add it to the .env file before using AI features.")
    demo.launch(server_name="127.0.0.1", server_port=7860)
