import cv2
import numpy as np
from matplotlib import pyplot as plt
import csv
import os
import glob   


uploaded = {}
for fn in glob.glob("uploads/.jpg") + glob.glob("uploads/.jpeg") + glob.glob("uploads/*.png"):
    uploaded[os.path.basename(fn)] = fn    


csv_filename = "cow_keypoints.csv"
header = ["filename", "top_left_x", "top_left_y", "top_right_x", "top_right_y", 
          "center_x", "center_y", "body_length", "body_height"]

with open(csv_filename, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header)


for fn in uploaded.keys():
    image_path = uploaded[fn] 
    image = cv2.imread(image_path)
    height, width = image.shape[:2]


    mask = np.zeros(image.shape[:2], np.uint8)
    bgdModel = np.zeros((1,65), np.float64)
    fgdModel = np.zeros((1,65), np.float64)
    rect = (10, 10, width-20, height-20)  
    cv2.grabCut(image, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
    mask2 = np.where((mask==2)|(mask==0),0,1).astype('uint8')
    cow_only = image * mask2[:,:,np.newaxis]

    
    gray = cv2.cvtColor(cow_only, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    
    kernel = np.ones((3,3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        print(f"No contour detected for {fn}, skipping.")
        continue
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    cnt = contours[0]


    contour_image = image.copy()
    cv2.drawContours(contour_image, [cnt], -1, (0,255,0), 3)

    
    x, y, w, h = cv2.boundingRect(cnt)
    keypoints = [
        (x, y),          
        (x+w, y),        
        (x, y+h),        
        (x+w, y+h),      
        (x+w//2, y+h//2) 
    ]
    for (kx, ky) in keypoints:
        cv2.circle(contour_image, (kx, ky), 8, (0,0,255), -1)


    plt.figure(figsize=(8,8))
    plt.title(fn)
    plt.imshow(cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()

    
    body_length = w
    body_height = h
    data = [fn, x, y, x+w, y, x+w//2, y+h//2, body_length, body_height]
    with open(csv_filename, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(data)

print(f"\n✅ All keypoints saved to {csv_filename}")