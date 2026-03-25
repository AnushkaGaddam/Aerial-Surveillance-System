# Aerial-Surveillance-System
Context Aware Aerial surveillance And Monitoring System
An advanced Aerial Surveillance System built using Python, OpenCV, and YOLOv8 (Ultralytics) that detects real-time activities and sends alerts via WhatsApp.

Project Overview
This system performs intelligent monitoring of video streams and detects critical events such as:
Restricted Area Intrusion
Person Collapse Detection
Accident Detection
Fighting Detection
Chase Detection

Key Features
Real-time object detection using YOLOv8
Object tracking with unique IDs
Speed-based movement analysis
Mouse-drawn restricted area detection
Smart event detection logic
WhatsApp alert integration
Siren sound alert system
Cooldown mechanism to avoid spam alerts

Detection Logic
The system detects events based on:
1. Intrusion Detection
Detects when a person enters a user-defined restricted area.
2. Collapse Detection
Detects when a person falls (horizontal position + low movement).
3. Accident Detection
Detects collisions between vehicles (car, truck, bus).
4. Fighting Detection
Detects aggressive interaction between two persons (close + high speed).
5. Chase Detection
Detects when two persons are moving fast in close proximity.

Tech Stack
Python
OpenCV
YOLOv8 (Ultralytics)
NumPy
Pygame
PyWhatKit (WhatsApp API)

Future Enhancements
Weapon detection (gun/knife)
Web dashboard for monitoring
Analytics and reporting
Behavior prediction using AI
Cloud integration
