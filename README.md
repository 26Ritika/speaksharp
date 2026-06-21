# SpeakSharp

A real-time interview coaching web app that uses your webcam and microphone to analyze posture, facial emotion, speech patterns, and body language — giving live feedback to help you improve your interview help# What it does

- **Pose tracking** — tracks 13 skeletal keypoints to score posture, shoulder symmetry, spine alignment, and head angle
- **Emotion detection** — classifies 7 emotions (happy, neutral, surprised, sad, fearful, angry, disgusted) from facial pixel analysis
- **Body language scoring** — detects 10 gesture signals including nodding, hand gestures, arms crossed, face touching, and micro-expressions
- **Speech analysis** — tracks words-per-minute, filler-word frequency (um, uh, like...), and live transcript with highlighted fillers
- **Confidence score** — combines all signals into a single weighted score (0–100) updated in real time
- **AI coaching** — generates personalized feedback every 30 seconds based on your live performance
- **Session history** — saves past sessions locally with downloadable text reports

## Tech stack

- React (Vite)
- Web Speech API (speech-to-text)
- Web Audio API (volume/waveform)
- Canvas API (pose rendering, pixel-based emotion/body-language analysis)
- LLM API (coaching feedback)

## How it works

1. Click **Start** — grants camera and microphone access
2. The app analyzes your video frame and audio in real time
3. Live scores update for posture, eye contact, speech clarity, body language, and emotion
4. Every 30 seconds, an AI coach gives short, specific feedback
5. Click **Stop & Save** to store the session and download a report

## Running locally

```bash
npm install
npm run dev
