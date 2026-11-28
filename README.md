# MV_measurement
A. Physical Setup 
 1. Camera Setup: Mount a standard webcam in a fixed top-down (perpendicular/orthogonal) position pointing directly at the measurement plane to 
eliminate perspective distortion.
 2. Background / Reference Plane: Place objects on a clean, solid background (e.g., 
standard white paper). 
 3. Reference Object / Marker: Include a reference object of known dimensions (e.g., the known width/height, such as handphone, or a standard calibration square) to derive the scale factor.

B. Image Processing Pipeline 
Your algorithm should follow a modular pipeline. The following shows the suggested pipeline of 
the steps involved as discussed in the class tutorials 
1. Input Handling & Resizing: Capture live stream frames or load captured high-resolution 
images. 
2. Preprocessing: Convert image to grayscale, apply Gaussian blur smoothing to suppress 
noise, and execute Canny edge detection. 
3. Thresholding: Convert grayscale image to binary image. Choose suitable threshold 
value based on your own analysis. 
4. Morphological Operations: Apply morphological such as dilation/closing to bridge 
fragmented segments, remove noise from small segments. 
5. Connected component analysis: Identify connected pixels that correspond to object of 
interest 
6. Measurement of objects: Use regionprop function from skimage library. You can also 
use OpenCV as well. Comparing different methods will be excellent work.

Tools for this projects: Python, Open CV, vs code.
