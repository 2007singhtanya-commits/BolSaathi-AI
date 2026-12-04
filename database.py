
import sqlite3
from pathlib import Path

# Get the project folder location
BASE_DIR = Path(__file__).resolve().parent

# Database file location
DB_PATH = BASE_DIR / "bolsaathi.db"


def create_database(quiet=False):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            service TEXT NOT NULL,
            appointment_date TEXT NOT NULL,
            appointment_time TEXT NOT NULL,
            status TEXT DEFAULT 'Confirmed',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Add category column to existing databases if needed
    cursor.execute("PRAGMA table_info(appointments)")
    columns = [column[1] for column in cursor.fetchall()]
    if "category" not in columns:
        cursor.execute("ALTER TABLE appointments ADD COLUMN category TEXT")

    conn.commit()
    conn.close()

    if not quiet:
        print("Database and appointments table created successfully!")


if __name__ == "__main__":
    create_database()


def save_appointment(name, service, appointment_date, appointment_time, category=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id FROM appointments
        WHERE service = ?
        AND appointment_date = ?
        AND appointment_time = ?
        AND status = 'Confirmed'
    """, (service, appointment_date, appointment_time))

    existing = cursor.fetchone()

    if existing:
        conn.close()
        raise ValueError(
            "This appointment slot is already booked. Please choose another time."
        )

    cursor.execute("""
        INSERT INTO appointments
        (name, service, appointment_date, appointment_time, category)
        VALUES (?, ?, ?, ?, ?)
    """, (name, service, appointment_date, appointment_time, category))

    appointment_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return appointment_id


def get_appointments():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM appointments")

    appointments = cursor.fetchall()

    conn.close()

    return appointments

def cancel_appointment(appointment_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE appointments
        SET status = 'Cancelled'
        WHERE id = ? AND status = 'Confirmed'
    """, (appointment_id,))

    updated = cursor.rowcount
    conn.commit()
    conn.close()

    return updated

if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, name, category, service,
               appointment_date, appointment_time
        FROM appointments
    """)

    for row in cursor.fetchall():
        print(row)

    conn.close()
