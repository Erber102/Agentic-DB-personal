import sqlite3

# connect to sqlite
conn = sqlite3.connect('my_lab.db')

cursor = conn.cursor()

# initalize
print("Creating tables...")
cursor.execute('''
CREATE TABLE IF NOT EXISTS professors (
    id INT PRIMARY KEY,
    name VARCHAR(100),
    research_area TEXT
);
''')

cursor.execute('''
CREATE TABLE IF NOT EXISTS publications (
    id INT PRIMARY KEY,
    title TEXT,
    lead_author_id INT,
    year INT,
    FOREIGN KEY (lead_author_id) REFERENCES professors(id)
);
''')
print("...Tables created successfully.")

# Insert data
print("Inserting data...")
try:
    cursor.execute("INSERT INTO professors (id, name, research_area) VALUES (1, 'Pieter Abbeel', 'AI Agents, Robotics')")
    cursor.execute("INSERT INTO professors (id, name, research_area) VALUES (2, 'Dan Klein', 'Natural Language Processing')")

    cursor.execute("INSERT INTO publications (id, title, lead_author_id, year) VALUES (101, 'Autonomous reinforcement learning', 1, 2023)")
    cursor.execute("INSERT INTO publications (id, title, lead_author_id, year) VALUES (102, 'A syntax-based model for NLP', 2, 2022)")
    
    print("...Data inserted successfully.")
except sqlite3.IntegrityError:
    print("...Data already exists. Skipping insertion.")


conn.commit()
conn.close()

print("\nDatabase 'my_lab.db' is ready.")