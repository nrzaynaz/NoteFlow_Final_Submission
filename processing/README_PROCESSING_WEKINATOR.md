# Processing + Wekinator Wrist Classifier

This folder contains the Processing sketch used to send wrist posture features to Wekinator.

`WristPosture_InputSender.pde` opens the webcam, crops the wrist area, extracts 12 compact visual features, and sends them to Wekinator.

```text
/wek/inputs → 127.0.0.1:6448
```

Use Wekinator with:

```text
Inputs: 12
Outputs: 1 classifier output
Classes: 2
1 = wrist_ok
2 = wrist_bent
```

Wekinator should send the predicted class to Python:

```text
/wek/outputs → 127.0.0.1:9003
```
