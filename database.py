import sqlite3

def create_connection(db_file='emails.db'):
    conn = sqlite3.connect(db_file)
    return conn

def create_table():
    conn = create_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email_text TEXT NOT NULL,
            prediction TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def insert_review(review_text, prediction):
    conn = create_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO Emails (email_text, prediction)
        VALUES (?, ?)
    ''', (review_text, prediction))
    conn.commit()
    conn.close()

def fetch_all_reviews():
    conn = create_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM Emails')
    rows = cursor.fetchall()
    conn.close()
    return rows

