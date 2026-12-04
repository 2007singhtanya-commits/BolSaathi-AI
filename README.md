# ✦ BolSaathi AI

**A Multilingual AI-Powered Voice and Text Appointment Assistant**

BolSaathi AI is an AI-powered appointment assistant designed to make appointment management easier through natural conversations. It supports Hindi, English and Hinglish, allowing users to interact through text or voice.

## ✨ Features

- **Multilingual AI Assistant:** Communicate in Hindi, English and Hinglish.
- **Voice Interaction:** Speak naturally using microphone input.
- **AI-Powered Conversations:** Get conversational assistance using Groq.
- **Appointment Booking:** Submit appointment requests through the assistant.
- **View Appointments:** View saved appointment details and appointment IDs.
- **Cancel Appointments:** Cancel appointments using their IDs.
- **Service Categories:** Explore services across healthcare, salon and beauty, professional services, automobile, fitness and wellness, and education.
- **Text-to-Speech:** Receive spoken responses through Edge TTS.
- **Database Management:** Store appointment information using SQLite.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Gradio | Web interface |
| Groq API | AI conversations and speech recognition |
| Whisper | Speech-to-text |
| Edge TTS | Text-to-speech |
| SQLite | Appointment storage |
| python-dotenv | Environment variable management |

## 📂 Project Structure

```text
BolSaathi-AI/
│
├── app.py
├── database.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/2007singhtanya-commits/BolSaathi-AI.git
```

### 2. Open the project directory

```bash
cd BolSaathi-AI
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure your API key

Create a `.env` file in the project directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get an API key from [Groq Console](https://console.groq.com/).

**Never share or upload your actual API key.**

### 6. Run the application

```bash
python app.py
```

Open the local Gradio URL displayed in your terminal.

## ⚙️ How It Works

1. The user interacts with BolSaathi AI through text or voice.
2. Voice input is converted into text using Whisper.
3. The AI processes the user's message using Groq.
4. The assistant responds in the appropriate language.
5. Appointment information is stored in an SQLite database.
6. Edge TTS generates spoken responses for voice interactions.

## ⚠️ Important Note

BolSaathi AI stores appointment requests locally. It does not currently connect to real service providers or verify live appointment availability.

## 🔮 Future Improvements

- Enhanced conversational intelligence.
- Improved responsive user interface.
- Additional accessibility features.
- Online deployment and database integration.
- Further improvements to appointment management.

## 👩‍💻 Developer

**Tanya Singh**

GitHub: [2007singhtanya-commits](https://github.com/2007singhtanya-commits)

LinkedIn: [Tanya Singh](https://www.linkedin.com/in/tanya-singh-04565937b)

---

*BolSaathi AI — Making everyday appointment management simpler through AI.*
