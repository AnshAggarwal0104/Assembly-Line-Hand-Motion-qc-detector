import cv2

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker_img = cv2.aruco.generateImageMarker(aruco_dict, 0, 300)
cv2.imwrite("aruco_marker_0.png", marker_img)
print("Saved aruco_marker_0.png — attach this to your assembly part prototype.")
