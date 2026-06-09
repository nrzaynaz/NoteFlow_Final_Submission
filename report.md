# NoteFlow / Simply Violin — Technical Report

## Concept

NoteFlow is an interactive audiovisual system for beginner violin practice. The user plays a short melody one note at a time, and the system listens through the microphone. The played pitch is compared with the expected note, and the interface gives immediate feedback: correct, sharp, flat, unstable, or silent. The goal is to make practice feel more responsive than a static tuner by turning each played note into a small real-time audiovisual event.

The project also adds a second sensing layer for posture. A webcam observes the left wrist, and Wekinator classifies the posture as either correct or bent. This makes the system multimodal: it reacts both to the sound of the instrument and to the physical gesture of the player.

## System Architecture

The project is divided into independent components that communicate through OSC messages. This follows the course idea of using different tools as cooperating agents.

### Audio sensing and practice interface

The first Python program, `sensing_practice.py`, captures microphone input and estimates the played pitch using an autocorrelation-based method. From the audio stream it extracts the detected frequency, pitch error in cents, RMS volume, and pitch stability. It also manages the practice logic: the current note advances only when the pitch is correct, stable, loud enough, and held for the duration required by the section tempo.

The interface shows the current melody section, the expected note, a simple staff preview, a pitch meter, and a progress bar that fills while the note is held correctly.

### ML classification and audiovisual rendering

The second Python program, `ml_renderer.py`, receives the audio features through OSC and applies a small trained classifier. The classifier predicts one of five states: `correct`, `sharp`, `flat`, `unstable`, or `silent`. The predicted state is sent back to the practice interface and is also used to drive the renderer. The renderer changes color, motion, and short sound reactions according to the state.

The model is trained by `train_model.py` using synthetic labeled data. This choice keeps the prototype reproducible: the model can be regenerated at any time without requiring recorded violin datasets.

### Wrist posture classification

The Processing sketch `WristPosture_InputSender.pde` opens the webcam and crops a region where the player places the left wrist. Instead of sending the whole image, it extracts 12 compact visual features from the cropped area: brightness, contrast, dark-pixel ratio, center of mass, spread, left-right balance, top-bottom balance, diagonal balance, orientation, and motion. These features are sent to Wekinator using `/wek/inputs`.

Wekinator is trained as a two-class classifier. Class `1` means `wrist_ok`, and class `2` means `wrist_bent`. Its output is sent to the Python sensing interface on `/wek/outputs`. The Python interface displays the wrist state and forwards it to the renderer.

## OSC Communication

The main OSC messages are:

```text
/violin/features note_index expected_freq detected_freq pitch_error_cents volume stability
/violin/feedback state confidence pitch_error_cents
/violin/posture class_id posture_label confidence
/wek/inputs 12_visual_features
/wek/outputs class_id
```

This message-based structure makes the project modular: the audio system, renderer, Processing sketch, and Wekinator can run as separate programs while still behaving like one interactive system.

## Technologies

The project uses Python for audio analysis, machine learning, OSC communication, and the main visual interface. The main libraries are `sounddevice`, `numpy`, `python-osc`, `scikit-learn`, `joblib`, and `pygame`. Processing is used for webcam capture and visual feature extraction. Wekinator is used for interactive training of the wrist posture classifier.

## Limitations and Future Work

This is a prototype, not a professional violin teaching system. The pitch detector works best in a quiet environment, and the wrist classifier depends on lighting, background, and camera position. Future versions could use a more robust pitch detector, more posture classes, hand landmarks, or real labeled recordings. The interface could also support a previous-section button, custom melodies, or automatic note extraction from uploaded sheet music.
