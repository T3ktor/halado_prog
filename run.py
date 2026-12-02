"""
Kézírott Számjegy- és Képletfelismerő Webalkalmazás Indító Script.
Használat:
    python run.py
vagy
    ./venv/bin/python run.py
"""

import uvicorn
import os

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"\n=======================================================")
    print(f"  Handwritten Math & Digit Recognizer Szerver Indul")
    print(f"  Elérhetőség: http://{host}:{port}")
    print(f"  Leállítás: Ctrl + C")
    print(f"=======================================================\n")
    uvicorn.run("app.main:app", host=host, port=port, reload=True)
