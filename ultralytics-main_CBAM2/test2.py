import sys 
sys.path.insert(0, r"C:\Users\rgie0\OneDrive\Desktop\tisis\ultra\New Folder\ultralytics")  

from ultralytics import YOLO 
from ultralytics.nn.modules.attention import CBAM 

print(CBAM)

yaml_path = r"C:\Users\rgie0\OneDrive\Desktop\tisis\ultra\New folder\ultralytics\ultralytics\cfg\models\v8\yolov8_cbam-backbone2.yaml" 

model = YOLO(yaml_path) 

print("Model loaded successfully!")
