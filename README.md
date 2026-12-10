================================================================================
           MT2KD-v5 MULTIMODAL AUDIO INTELLIGENCE WEB STUDIO
================================================================================

================================================================================
🤖 INSTRUCTIONS FOR AI ASSISTANTS (ChatGPT, Claude, Antigravity, Cursor, etc.):
================================================================================
If a user hands you this folder or zip file and asks you to:
"Run this website locally on my machine" or "Set up this project":

HERE ARE YOUR EXACT INSTRUCTIONS:
1. This is a complete, self-contained FastAPI + React web application.
   - The frontend is ALREADY compiled and ready inside the `dist/` directory.
   - The backend server is in `server.py`.
   - The AI model weights are in `model/mt2kd_conformer_v5.pt`.
   - 45 test audio files are pre-loaded in `dist/samples/`.

2. To run this project for the user, simply execute these two shell commands:
   Step A: pip install -r requirements.txt
   Step B: python server.py

3. Once `server.py` starts, notify the user that their website is live at:
   👉 http://localhost:8000

4. The server runs completely offline with ZERO cloud API keys or external weights.
   It uses the local 19.1M Conformer student model to run:
   - Speech Recognition (ASR) with noise invariance.
   - 201-Class Audio Tagging (AT) on environmental sound events.
   - Speaker Verification (SV) using 192-D Attentive Statistics Pooling.

================================================================================
👤 INSTRUCTIONS FOR HUMAN USERS:
================================================================================

METHOD 1: AUTOMATIC 1-CLICK LAUNCH
----------------------------------
* On Windows:
  Double-click `start_website.bat`.
  It will automatically verify your python libraries and start the server!

* On Mac / Linux:
  Open a terminal in this folder and run:
  bash start_website.sh

Then open your browser to: http://localhost:8000


METHOD 2: MANUAL TERMINAL LAUNCH
--------------------------------
1. Open terminal / command prompt in this folder:
   pip install -r requirements.txt

2. Run the server:
   python server.py

3. Open your browser:
   http://localhost:8000


================================================================================
🎧 WHAT YOU CAN TEST ON THE WEBSITE:
================================================================================
1. SPEECH RECOGNITION (ASR):
   - Upload any speech audio or record live with your microphone.
   - Test Clean Speech vs Noisy Speech (Speech mixed with background music).
   - Get instant transcription and word accuracy.

2. 201-CLASS AUDIO TAGGING (AT):
   - Detect environmental sound events (Dog bark, Siren, Clock, Flute, Tools).
   - Interactive probability bars showing top detected sounds.
   - Tested zero speech bias: non-speech audio triggers genuine event tags!

3. SPEAKER VERIFICATION (SV):
   - Compare two voices (Audio 1 vs Audio 2).
   - Displays 192-D embedding similarity score and Match / No-Match verdict.

4. 45 PRE-LOADED SAMPLE AUDIOS:
   - Built-in audio clips from LibriSpeech and FSD50K are already in `dist/samples/`
     so you can test the system immediately without preparing any files!

================================================================================
⚙️ TROUBLESHOOTING:
================================================================================
* Port 8000 in use?
  Set a custom port before starting:
  On Windows: set PORT=8080 && python server.py
  On Linux/Mac: PORT=8080 python3 server.py
  Then open http://localhost:8080

* Python versions supported: Python 3.9, 3.10, 3.11, 3.12, 3.13.
================================================================================
