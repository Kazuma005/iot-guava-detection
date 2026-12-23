import requests
import numpy as np
import cv2


while True:
    images = requests.get("http://192.168.1.22:8080/shot.jpg")
    video = np.array(bytearray(images.content), dtype = np.uint8)
    frame = cv2.imdecode(video, -1)
    # cv2.imshow('frame', frame)
    if(cv2.waitKey(1) and 0xFF==ord('q')):
        break

