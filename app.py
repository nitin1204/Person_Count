from flask import Flask,render_template,request
import os
# from person_count import person_count
import cv2
from ultralytics import YOLO

app = Flask(__name__)
model = YOLO("yolov8n.pt")
@app.route("/")
def home():
    return render_template("index.html",)
@app.route("/count", methods=["POST"])      
def person_count():
    model = YOLO("yolov8n.pt")
    file = request.files['file']
    path = os.path.join("static",file.filename)
    file.save(path)
    img = cv2.imread(path)
    result = model(img)
    count = 0
    for r in result:
        for box in r.boxes:
            if int(box.cls[0])==0:
                count +=1
    print("person count ",count)
    return render_template("index.html", count=count,filename = file.filename)
    image = cv2.imshow("image",img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    app.run(debug=True)
