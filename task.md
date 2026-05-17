The task is to convert the YOLO11N model to RKNN format for frigate inferencing on a RK3588 board. 


1. Analyze the inference and post processing code in frigate.
  a. look at references\frigate\frigate\detectors\detection_runners.py RKNNModelRunner to understand how the rknn model is executed.
  b. look at references\frigate\frigate\detectors\plugins\rknn.py to see how the results are processed.
  c. understand the model input/output format and data type.

2. Download the yolo11m model using ultralytics. Example
    ```
    from ultralytics import YOLO
    model = YOLO("yolo11n.pt")
    ```
    this should produce a yolo11n.onnx file.

3. Modify the yolo11m model such that the input and output formats are compatible with the frigate detector in step 1

4. Export the yolo11m model to onnx format.

5. Convert the onnx model to rknn format using the rknn-convert tool. You can look at references\rknn_model_zoo\examples\yolo11\python\convert.py for an example. convert with int8 quantization and target platform rk3588.



6. The python env for this project is located in .venv. Call .venv/bin/activate.fish to activate it. 