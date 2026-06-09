# Note Flow - Simply Violin

Participant:
Name: Aynaz
Surname: Noroozbakyani
Student ID: s306354

Note Flow is a real-time audiovisual practice system for beginner violin players. It listens to the violin through the microphone, checks the played pitch against a short melody, and gives immediate visual and sound feedback. A second interaction layer uses a webcam and Wekinator to classify the player’s left-wrist posture as either correct or bent.

The project demonstrates a small multimodal Human-Computer Interaction pipeline: audio sensing, visual sensing, feature extraction, machine learning classification, OSC communication, and real-time feedback.

## Main features

- Real-time microphone input.
- Autocorrelation-based pitch detection.
- Pitch error calculation in cents.
- Stability and volume estimation.
- Tempo-based note hold progress.
- Practice sections inspired by *Canon in D*.
- Python ML classifier for note feedback: `correct`, `sharp`, `flat`, `unstable`, and `silent`.
- Pygame interface with melody boxes, staff preview, pitch meter, progress bar, and feedback state.
- Webcam-based wrist posture classifier using Processing and Wekinator.
- OSC communication between the audio system, renderer, Processing, and Wekinator.

## Project structure

```text
NoteFlow_Final_Submission/
├── README.md
├── HOW_TO_RUN.md
├── report.md
├── python/
│   ├── melody.py
│   ├── pitch_utils.py
│   ├── train_model.py
│   ├── model.pkl
│   ├── sensing_practice.py
│   ├── ml_renderer.py
│   └── requirements.txt
├── processing/
│   └── WristPosture_InputSender/
│       └── WristPosture_InputSender.pde
└── wekinator/
    ├── WekinatorProject.wekproj
    ├── inputConfig.xml
    ├── outputConfig.xml
    └── currentData.arff
```

## System architecture

The system is divided into three active parts.

### 1. Python sensing and practice interface

`sensing_practice.py` captures microphone audio and extracts the current musical features. It also displays the main practice interface. The current target note, detected note, pitch error, stability, note progress, and wrist posture warning are shown to the user.

It sends audio features to the renderer with:

```text
/violin/features note_index expected_freq detected_freq pitch_error_cents volume stability
```

It receives note feedback with:

```text
/violin/feedback state confidence pitch_error_cents
```

It also listens directly to Wekinator posture output on port `9003` and forwards the posture state to the renderer.

### 2. Python ML renderer

`ml_renderer.py` receives the feature stream, loads `model.pkl`, classifies the performance state, sends feedback back to the practice interface, and renders an audiovisual feedback window.

The ML model is trained by `train_model.py` using synthetic examples for five feedback classes. The model is intentionally small because the goal of the project is to demonstrate the full real-time interaction pipeline clearly.

### 3. Processing + Wekinator wrist classifier

`WristPosture_InputSender.pde` opens the webcam, crops the wrist area, extracts 12 simple visual features, and sends them to Wekinator. The features include brightness, contrast, dark-pixel ratio, center of mass, spread, balance, diagonal balance, orientation, and motion.

Wekinator is configured as a two-class classifier:

```text
1 = wrist_ok
2 = wrist_bent
```

## OSC ports

| Sender | Receiver | Address | Port | Purpose |
|---|---|---:|---:|---|
| Processing | Wekinator | `/wek/inputs` | 6448 | 12 wrist posture features |
| Wekinator | Python sensing | `/wek/outputs` | 9003 | Wrist class prediction |
| Python sensing | Python renderer | `/violin/features` | 9000 | Audio features |
| Python renderer | Python sensing | `/violin/feedback` | 9001 | Note feedback |
| Python sensing | Python renderer | `/violin/posture` | 9002 | Forwarded wrist posture state |


## Prototype limitations

This is not a professional violin tutor. The pitch detector works best in a quiet environment, and the wrist classifier depends on stable lighting and camera position. The goal is to show a working creative-computing prototype with clear sensing, learning, communication, and feedback behavior.

Note: sensing_practice.py requires microphone/audio device access. It may not run correctly inside the Crownlabs VM if no ALSA/default audio device is available. In that case, run it locally on a machine with microphone/audio support.