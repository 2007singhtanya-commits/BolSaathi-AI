# BolSaathi AI – Testing Report

## 1. Testing Overview

BolSaathi AI was tested to verify its text-based and voice-based interactions, multilingual support, appointment booking, appointment viewing, and cancellation features.

## 2. Testing Environment

- **Language:** Python
- **Interface:** Gradio
- **AI Model:** Groq – GPT-OSS-20B
- **Speech Recognition:** Groq Whisper
- **Text-to-Speech:** Edge TTS
- **Database:** SQLite
- **Operating System:** Windows

## 3. Functional Testing

| Test Case | Expected Result | Status |
|---|---|---|
| Text conversation | Assistant responds to user messages | Passed |
| Hindi interaction | Assistant understands and responds in Hindi | Passed |
| English interaction | Assistant understands and responds in English | Passed |
| Voice input | Speech is converted into text | Passed |
| Voice response | Assistant generates spoken responses | Passed |
| Appointment booking | Appointment details are saved | Passed |
| Appointment ID | Unique appointment ID is displayed | Passed |
| View appointments | Saved appointments are displayed | Passed |
| Cancel appointment | Appointment is cancelled using its ID | Passed |
| Service categories | Available service categories are displayed | Passed |
| Service conflict detection | Conflicting appointment requests are handled | Passed |
| Empty input handling | Empty messages are handled without crashing | Passed |

## 4. Result

The tested features worked as expected during local testing. The application successfully combines AI-based conversation, speech recognition, text-to-speech, and SQLite database operations.

## 5. Limitations

- Appointment records are stored in a local SQLite database.
- The application does not connect to real service providers or verify their live availability.
- Internet connectivity and valid API access are required for cloud-based AI and speech-processing features.

## 6. Conclusion

Testing confirmed that the main text, voice, and appointment-management features of BolSaathi AI are functional in the local development environment.
