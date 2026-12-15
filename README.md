<div align="center">

<h1>Real-Time Facial Emotion Detection</h1>

<p>PyTorch CNN trained on FER2013 with OpenCV face detection and live confidence overlay</p>

<img src="https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/PyTorch-CNN-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
<img src="https://img.shields.io/badge/OpenCV- Haar%20Cascade-5C3EE8?style=flat-square&logo=opencv&logoColor=white" />
<img src="https://img.shields.io/badge/Dataset-FER2013-0F172A?style=flat-square" />

</div>

<hr>

<p><b>Overview</b></p>

<ul>
  <li>Detects facial emotions in real time using a 3-block Convolutional Neural Network in PyTorch and Haar Cascade face detection in OpenCV.</li>
  <li>Supports both 7-class checkpoint inference (<code>models/emotion_cnn.pth</code>) and 5-class mapping/filtering (<code>Angry</code>, <code>Happy</code>, <code>Sad</code>, <code>Surprised</code>, <code>Neutral</code>).</li>
  <li>Draws a bounding box around each detected face and displays the predicted emotion with its <code>Softmax</code> confidence percentage.</li>
</ul>

<hr>

<p><b>Emotions Supported</b></p>

<table>
  <thead>
    <tr>
      <th>Mode</th>
      <th>Classes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>7-Class Model</b></td>
      <td><code>Angry</code>, <code>Disgust</code>, <code>Fear</code>, <code>Happy</code>, <code>Sad</code>, <code>Surprise</code>, <code>Neutral</code></td>
    </tr>
    <tr>
      <td><b>5-Class Option</b></td>
      <td><code>Angry</code>, <code>Happy</code>, <code>Sad</code>, <code>Surprised</code>, <code>Neutral</code></td>
    </tr>
  </tbody>
</table>

<hr>

<p><b>Architecture &amp; Pipeline</b></p>

<ul>
  <li><b>Preprocessing:</b> Converts <code>48x48</code> grayscale FER2013 pixel rows into <code>(N, 1, 48, 48)</code> float32 tensors normalized to <code>[0.0, 1.0]</code> (<code>/ 255.0</code>), with stratified split, balanced class weights, and <code>RandomHorizontalFlip</code>.</li>
  <li><b>CNN Backbone:</b> Three <code>Conv2d (3x3, padding=1)</code> + <code>BatchNorm2d</code> + <code>ReLU</code> + <code>MaxPool2d(2)</code> blocks (<code>32 -&gt; 64 -&gt; 128</code> channels, reducing <code>48x48</code> to <code>6x6</code>) with <code>Dropout2d(0.2)</code>.</li>
  <li><b>Classifier Head:</b> <code>Flatten()</code> (<code>128 * 6 * 6 = 4608</code>) &rarr; <code>Linear(4608, 256)</code> &rarr; <code>BatchNorm1d</code> &rarr; <code>ReLU</code> &rarr; <code>Dropout(0.5)</code> &rarr; <code>Linear(256, num_classes)</code>.</li>
  <li><b>Live Inference:</b> Crops detected face ROI from grayscale webcam frames, resizes to <code>48x48</code>, runs <code>model(tensor)</code> under <code>torch.no_grad()</code>, and applies <code>F.softmax(..., dim=1)</code>.</li>
</ul>

<hr>

<p><b>Project Structure</b></p>

<ul>
  <li><code>train_pytorch.py</code> &mdash; Dataset loading, preprocessing, CNN definition, and training loop</li>
  <li><code>realtime_pytorch.py</code> &mdash; Webcam capture, face detection, and live label + confidence rendering</li>
  <li><code>models/emotion_cnn.pth</code> &mdash; Saved model checkpoint</li>
  <li><code>data/fer2013.csv</code> &mdash; Dataset CSV (ignored via <code>.gitignore</code>)</li>
  <li><code>requirements.txt</code> &mdash; Project dependencies</li>
</ul>

<hr>

<p><b>Setup &amp; How to Run</b></p>

<ul>
  <li>Install dependencies: <code>pip install -r requirements.txt</code> and <code>pip install "opencv-python&lt;5"</code></li>
  <li>Download <code>fer2013.csv</code> (<code>deadskull7/fer2013</code> on Kaggle)[cite: 8] and place it at <code>data/fer2013.csv</code></li>
  <li>Train the model: <code>python train_pytorch.py</code></li>
  <li>Run live detection: <code>python realtime_pytorch.py</code> (press <kbd>q</kbd> to quit)</li>
</ul>

<hr>

<p><b>Demo &amp; Privacy</b></p>

<ul>
  <li>For privacy-safe demos on LinkedIn or GitHub, display sample portrait images on a phone/screen in front of the camera and record with <kbd>Win</kbd> + <kbd>Shift</kbd> + <kbd>S</kbd> or <kbd>Win</kbd> + <kbd>Alt</kbd> + <kbd>R</kbd>.</li>
</ul>