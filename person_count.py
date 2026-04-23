import cv2
from ultralytics import YOLO

def person_count():
    model = YOLO("yolov8n.pt")

    img = cv2.imread("C:\\Users\\Dell\\Pictures\\multi_mens.jpg")
    result = model(img)
    count = 0


    for r in result:
        for box in r.boxes:
            if int(box.cls[0])==0:
                count +=1
    print("person count ",count)
    cv2.imshow("image",img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
person_count()