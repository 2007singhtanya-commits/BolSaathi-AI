# ✦ BolSaathi AI
### A Multilingual AI-Powered Voice and Text Appointment Assistant

BolSaathi AI is an AI-powered appointment assistant designed to make appointment management easier through natural conversations. It allows users to interact in **Hindi, English, and Hinglish** using either text or voice.

The project aims to make digital appointment management more accessible, especially for users who are more comfortable speaking in their preferred language rather than typing.

## 🎯 Problem Statement

Many appointment management systems require users to navigate multiple screens, fill out forms, and communicate in a particular language. This can make the process difficult for users who prefer voice-based interaction or are more comfortable communicating in regional languages.

BolSaathi AI addresses this by providing a conversational assistant that supports multilingual text and voice interaction.

## ✨ Key Features

- **Multilingual AI Assistant:** Communicate in Hindi, English, and Hinglish.
- **Voice Interaction:** Speak naturally using microphone input.
- **AI-Powered Conversations:** Get conversational responses using Groq.
- **Appointment Booking:** Create appointment records through natural conversations.
- **View Appointments:** Retrieve saved appointment details and appointment IDs.
- **Cancel Appointments:** Cancel appointments using their IDs.
- **Service Categories:** Explore services across six categories:
  - Healthcare
  - Salon and Beauty
  - Professional Services
  - Automobile
  - Fitness and Wellness
  - Education
- **Speech-to-Text:** Convert voice input into text using Whisper.
- **Text-to-Speech:** Receive spoken assistant responses using Edge TTS.
- **Database Management:** Store appointment information using SQLite.

## 🏗️ System Architecture

flowchart TD
    A[User] --> B[Gradio Interface]

    B --> C[Text Input]
    B --> D[Voice Input]

    D --> E[Groq Whisper Speech Recognition]
    E --> F[Recognized Text]

    C --> G[AI Processing]
    F --> G

    G --> H[Groq LLM - GPT OSS 20B]
    H --> I[Appointment Assistant Logic]

    I --> J[SQLite Database]
    J --> K[Save / View / Cancel Appointments]

    I --> L[Text Response]
    I --> M[Edge TTS]
    M --> N[Spoken Response]

    L --> B
    N --> B

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Gradio | Web-based user interface |
| Groq API | AI conversations and speech recognition |
| Whisper | Speech-to-text conversion |
| Edge TTS | Text-to-speech generation |
| SQLite | Local appointment database |
| python-dotenv | Environment variable management |

## ⚙️ How It Works

1. The user interacts with BolSaathi AI through text or voice.
2. For voice input, Whisper converts speech into text.
3. The user's message is processed by the AI model through the Groq API.
4. The assistant generates a conversational response in the appropriate language.
5. When an appointment is requested, the application processes and stores the appointment details in SQLite.
6. Users can view saved appointments or cancel them using their appointment IDs.
7. Edge TTS generates spoken responses.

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

### Prerequisites

- Python installed on your computer
- Internet connection
- Groq API key

### 1. Clone the repository

```bash
git clone https://github.com/2007singhtanya-commits/BolSaathi-AI.git
```

### 2. Navigate to the project directory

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

### 5. Configure the API key

Create a `.env` file in the project directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get an API key from the [Groq Console](https://console.groq.com/).

**Important:** Never upload or share your actual API key. Keep your `.env` file private.

### 6. Run the application

```bash
python app.py
```

Open the local Gradio URL displayed in your terminal to use BolSaathi AI.


## 📸 Screenshots

### 1. Main Dashboard
![BolSaathi AI Dashboard](Screenshots/01-dashboard.png)

### 2. Text Conversation
![Text Chat](Screenshots/02-text%20chat.png)

### 3. Appointment Booking Summary
![Booking Summary](Screenshots/03-booking%20summary.png)

### 4. Appointment Cancellation
![Cancellation](Screenshots/04-cancellation.png)

### 5. Available Services
![Services](Screenshots/05-services.png)




## 🎥 Project Demonstration

Demo video:https://drive.google.com/file/d/1jv5k3t7iN_v190DRF4XzOz6YMjvSXqZ5/view?usp=drivesdk

## ⚠️ Current Limitations

- Appointment records are stored locally using SQLite.
- The application does not currently connect to real service providers.
- Live appointment availability and confirmation from service providers are not supported.
- The application requires an internet connection for its AI and speech services.

## 🔮 Future Scope

- Online deployment for wider accessibility.
- Integration with real service providers.
- Live appointment availability and confirmation.
- Enhanced conversational intelligence.
- Additional language support.
- Further accessibility and user-interface improvements.

## 👩‍💻 Developer

**Tanya Singh**

- GitHub: [2007singhtanya-commits](https://github.com/2007singhtanya-commits)
- LinkedIn: [Tanya Singh](https://www.linkedin.com/in/tanya-singh-04565937b)

---

*BolSaathi AI — Making everyday appointment management simpler through AI.*
