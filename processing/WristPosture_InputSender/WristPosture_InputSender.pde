/*
  WristPosture_InputSender
  Processing + Webcam + OSC input sketch for Wekinator.

  Purpose:
  - Opens the webcam.
  - Crops a controlled region where the left wrist should appear.
  - Extracts 12 simple posture-related features from the crop.
  - Sends the feature vector to Wekinator through OSC:
        address: /wek/inputs
        host:    127.0.0.1
        port:    6448

  Wekinator setup:
  - Inputs: 12
  - Outputs: 1 classifier output
  - Classes: 2
      1 = wrist_ok
      2 = wrist_bent

  Required Processing libraries:
  - Video library
  - oscP5
*/

import processing.video.*;
import oscP5.*;
import netP5.*;

Capture cam;
OscP5 oscP5;
NetAddress wekinator;

final int CAM_W = 640;
final int CAM_H = 480;

final int GRID = 25;
final int FEATURES = 12;
final int SEND_INTERVAL_MS = 33;

int cropX = 220;
int cropY = 130;
int cropW = 220;
int cropH = 220;

boolean mirrorView = false;
boolean sending = true;

int lastSendTime = 0;

float[] previousGrid = new float[GRID * GRID];

float lastMeanBrightness = 0;
float lastMotion = 0;
float lastDarkRatio = 0;
float lastCenterX = 0;
float lastCenterY = 0;
float lastSpreadX = 0;
float lastSpreadY = 0;
float lastOrientation = 0;

void setup() {
  size(900, 620);
  frameRate(30);

  String[] cameras = Capture.list();

  if (cameras.length == 0) {
    println("No camera found. Check macOS camera permissions for Processing.");
    exit();
  }

  cam = new Capture(this, CAM_W, CAM_H);
  cam.start();

  oscP5 = new OscP5(this, 12001);
  wekinator = new NetAddress("127.0.0.1", 6448);

  println("Sending 12 wrist posture features to Wekinator.");
  println("Wekinator input settings: 12 inputs, 1 classifier output, 2 classes.");
}

void draw() {
  background(248, 250, 252);

  if (cam.available()) {
    cam.read();
  }

  pushMatrix();

  if (mirrorView) {
    translate(CAM_W, 0);
    scale(-1, 1);
  }

  image(cam, 0, 0, CAM_W, CAM_H);
  popMatrix();

  int displayCropX = mirrorView ? CAM_W - cropX - cropW : cropX;

  noFill();
  strokeWeight(4);
  stroke(80, 180, 255);
  rect(displayCropX, cropY, cropW, cropH, 12);

  fill(255, 255, 255, 230);
  noStroke();
  rect(0, CAM_H, width, height - CAM_H);

  fill(52, 73, 102);
  textSize(18);
  text("WristPosture Input Sender", 20, 510);

  textSize(14);
  text("Place your LEFT WRIST inside the blue box.", 20, 535);
  text("Wekinator setup: 12 inputs | 1 classifier output | 2 classes", 20, 558);
  text("Controls: arrows move box | +/- resize | m mirror | s pause/resume", 20, 581);

  text("Sending: " + sending, 690, 515);
  text("Mirror: " + mirrorView, 690, 538);
  text("Mean: " + nf(lastMeanBrightness, 1, 3), 690, 561);
  text("Motion: " + nf(lastMotion, 1, 3), 690, 584);

  drawMiniPreview(690, 590, 150, 20);

  if (sending && millis() - lastSendTime > SEND_INTERVAL_MS) {
    sendFeaturesToWekinator();
    lastSendTime = millis();
  }
}

void sendFeaturesToWekinator() {
  cam.loadPixels();

  float[] grid = new float[GRID * GRID];

  float sum = 0;
  float sumSq = 0;

  for (int y = 0; y < GRID; y++) {
    for (int x = 0; x < GRID; x++) {
      int srcX = cropX + int((x + 0.5) * cropW / float(GRID));
      int srcY = cropY + int((y + 0.5) * cropH / float(GRID));

      srcX = constrain(srcX, 0, cam.width - 1);
      srcY = constrain(srcY, 0, cam.height - 1);

      color c = cam.pixels[srcY * cam.width + srcX];
      float gray = (red(c) + green(c) + blue(c)) / (3.0 * 255.0);

      int idx = y * GRID + x;
      grid[idx] = gray;

      sum += gray;
      sumSq += gray * gray;
    }
  }

  float mean = sum / float(GRID * GRID);
  float variance = max(0, (sumSq / float(GRID * GRID)) - mean * mean);
  float stdValue = sqrt(variance);

  float threshold = constrain(mean - 0.06, 0.05, 0.80);

  float darkCount = 0;

  float weightedX = 0;
  float weightedY = 0;
  float weightSum = 0;

  float leftSum = 0;
  float rightSum = 0;
  float topSum = 0;
  float bottomSum = 0;
  float diag1Sum = 0;
  float diag2Sum = 0;

  float motionSum = 0;

  for (int y = 0; y < GRID; y++) {
    for (int x = 0; x < GRID; x++) {
      int idx = y * GRID + x;
      float gray = grid[idx];

      float darkness = max(0, threshold - gray);

      if (gray < threshold) {
        darkCount += 1;
      }

      weightedX += x * darkness;
      weightedY += y * darkness;
      weightSum += darkness;

      if (x < GRID / 2) {
        leftSum += darkness;
      } else {
        rightSum += darkness;
      }

      if (y < GRID / 2) {
        topSum += darkness;
      } else {
        bottomSum += darkness;
      }

      if (x > y) {
        diag1Sum += darkness;
      } else {
        diag2Sum += darkness;
      }

      motionSum += abs(gray - previousGrid[idx]);
      previousGrid[idx] = gray;
    }
  }

  float cx = 0.5;
  float cy = 0.5;

  if (weightSum > 0.0001) {
    cx = weightedX / weightSum / float(GRID - 1);
    cy = weightedY / weightSum / float(GRID - 1);
  }

  float spreadX = 0;
  float spreadY = 0;
  float covariance = 0;

  for (int y = 0; y < GRID; y++) {
    for (int x = 0; x < GRID; x++) {
      int idx = y * GRID + x;
      float gray = grid[idx];
      float darkness = max(0, threshold - gray);

      float nx = x / float(GRID - 1);
      float ny = y / float(GRID - 1);

      spreadX += darkness * sq(nx - cx);
      spreadY += darkness * sq(ny - cy);
      covariance += darkness * (nx - cx) * (ny - cy);
    }
  }

  if (weightSum > 0.0001) {
    spreadX = sqrt(spreadX / weightSum);
    spreadY = sqrt(spreadY / weightSum);
    covariance = covariance / weightSum;
  }

  float darkRatio = darkCount / float(GRID * GRID);
  float balanceLR = safeNormalize(rightSum - leftSum, rightSum + leftSum);
  float balanceTB = safeNormalize(bottomSum - topSum, bottomSum + topSum);
  float diagBalance = safeNormalize(diag1Sum - diag2Sum, diag1Sum + diag2Sum);
  float orientation = constrain((covariance + 0.25) / 0.5, 0, 1);
  float motion = motionSum / float(GRID * GRID);

  lastMeanBrightness = mean;
  lastMotion = motion;
  lastDarkRatio = darkRatio;
  lastCenterX = cx;
  lastCenterY = cy;
  lastSpreadX = spreadX;
  lastSpreadY = spreadY;
  lastOrientation = orientation;

  OscMessage msg = new OscMessage("/wek/inputs");

  msg.add(mean);
  msg.add(stdValue);
  msg.add(darkRatio);
  msg.add(cx);
  msg.add(cy);
  msg.add(spreadX);
  msg.add(spreadY);
  msg.add(balanceLR);
  msg.add(balanceTB);
  msg.add(diagBalance);
  msg.add(orientation);
  msg.add(motion);

  oscP5.send(msg, wekinator);
}

float safeNormalize(float numerator, float denominator) {
  if (abs(denominator) < 0.0001) {
    return 0.5;
  }

  float value = numerator / denominator;
  return constrain((value + 1.0) / 2.0, 0, 1);
}

void drawMiniPreview(int x0, int y0, int w, int h) {
  cam.loadPixels();

  noStroke();

  int cols = 25;
  int rows = 4;

  int cellW = max(1, w / cols);
  int cellH = max(1, h / rows);

  for (int y = 0; y < rows; y++) {
    for (int x = 0; x < cols; x++) {
      int srcX = cropX + int((x + 0.5) * cropW / float(cols));
      int srcY = cropY + int((y + 0.5) * cropH / float(rows));

      srcX = constrain(srcX, 0, cam.width - 1);
      srcY = constrain(srcY, 0, cam.height - 1);

      color c = cam.pixels[srcY * cam.width + srcX];
      float gray = (red(c) + green(c) + blue(c)) / 3.0;

      fill(gray);
      rect(x0 + x * cellW, y0 + y * cellH, cellW, cellH);
    }
  }
}

void keyPressed() {
  int step = keyEvent.isShiftDown() ? 20 : 8;

  if (keyCode == LEFT) {
    cropX -= step;
  }

  if (keyCode == RIGHT) {
    cropX += step;
  }

  if (keyCode == UP) {
    cropY -= step;
  }

  if (keyCode == DOWN) {
    cropY += step;
  }

  if (key == '+' || key == '=') {
    cropW += 10;
    cropH += 10;
  }

  if (key == '-' || key == '_') {
    cropW -= 10;
    cropH -= 10;
  }

  if (key == 'm' || key == 'M') {
    mirrorView = !mirrorView;
  }

  if (key == 's' || key == 'S') {
    sending = !sending;
  }

  cropW = constrain(cropW, 80, CAM_W);
  cropH = constrain(cropH, 80, CAM_H);

  cropX = constrain(cropX, 0, CAM_W - cropW);
  cropY = constrain(cropY, 0, CAM_H - cropH);
}
