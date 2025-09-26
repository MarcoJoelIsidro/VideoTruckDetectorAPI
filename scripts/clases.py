from ultralytics import YOLO

model = YOLO("C://Users//marco//Desktop//Trabajo//Freelance//Fullmindtech//DetecciónCamiones//Repositorios//DeteccionCamiones//models//yolov8s-oiv7.pt")
print(model.names)   # dict con {id: "nombre_clase"}