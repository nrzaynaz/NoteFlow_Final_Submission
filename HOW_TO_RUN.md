# How to Run NoteFlow / Simply Violin

Follow the steps in this order for the cleanest demo.

## 1. Install Python dependencies

Open Terminal and go to the Python folder:

```bash
cd NoteFlow_Final_Submission/python
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Train or refresh the note feedback model:

```bash
python train_model.py
```

This creates or updates `model.pkl`. A trained `model.pkl` is already included, but running this command makes sure the model matches the current code.

## 2. Start the Python renderer

Open Terminal 1:

```bash
cd NoteFlow_Final_Submission/python
source .venv/bin/activate
python ml_renderer.py
```

You should see messages like:

```text
[ML/Renderer] Listening for audio features on 127.0.0.1:9000
[ML/Renderer] Listening for posture on 127.0.0.1:9002
[ML/Renderer] Model loaded.
```

## 3. Start the Python sensing interface

Open Terminal 2:

```bash
cd NoteFlow_Final_Submission/python
source .venv/bin/activate
python sensing_practice.py
```

This opens the main practice window and starts listening to the microphone.

## 4. Install Processing libraries

Open Processing and install these libraries from:

```text
Sketch → Import Library → Manage Libraries...
```

Install:

```text
Video
oscP5
```

On macOS, also allow Processing to use the camera:

```text
System Settings → Privacy & Security → Camera → Processing
```

## 5. Open the Processing webcam sender

Open this sketch in Processing:

```text
processing/WristPosture_InputSender/WristPosture_InputSender.pde
```

Run it. You should see the webcam and a blue rectangle. Put your left wrist inside the rectangle.

Controls:

```text
Arrow keys       move the blue rectangle
Shift + arrows  move faster
+ / -            resize the rectangle
m                mirror/unmirror camera view
s                pause/resume OSC sending
```

The sketch sends 12 features to Wekinator:

```text
Address: /wek/inputs
Host: 127.0.0.1
Port: 6448
```

## 6. Open Wekinator

Use the included Wekinator files from the `wekinator/` folder, or create a new Wekinator project with these settings:

```text
Inputs: 12
Outputs: 1
Output type: Classifier
Classes: 2
```

Input OSC settings:

```text
Port: 6448
Address: /wek/inputs
```

Output OSC settings:

```text
Host: 127.0.0.1
Port: 9003
Address: /wek/outputs
```

Class meanings:

```text
1 = wrist_ok
2 = wrist_bent
```

## 7. Train or run the Wekinator classifier

For a new training session:

1. Select class `1`.
2. Place your wrist in a correct straight posture.
3. Record examples for about 10-20 seconds.
4. Select class `2`.
5. Bend the wrist into the wrong posture.
6. Record examples for about 10-20 seconds.
7. Click **Train**.
8. Click **Run**.

Keep the same webcam position, distance, and lighting during training and demo.

## 8. Recommended final demo order

```text
1. Python ml_renderer.py
2. Python sensing_practice.py
3. Processing WristPosture_InputSender
4. Wekinator → Train if needed → Run
```

Then play the expected violin note shown in the practice interface. The system should show pitch feedback and wrist posture feedback in real time.

## Troubleshooting

### Python cannot find the model

Run this inside the `python/` folder:

```bash
python train_model.py
```

### No microphone input

Make sure the correct microphone is selected in your system settings and that Terminal or Python has microphone permission.

### Wekinator receives no input

Check that Processing is running and sending to:

```text
127.0.0.1:6448
/wek/inputs
```

Also check that Wekinator is set to `12` inputs.

### Wrist feedback does not appear in Python

Check that Wekinator is running and sending to:

```text
127.0.0.1:9003
/wek/outputs
```

The sensing window forwards the posture state to the renderer on port `9002`.

### The wrist classifier is unstable

Use better lighting, avoid a busy background, keep the wrist inside the blue rectangle, and record more examples for both classes.
