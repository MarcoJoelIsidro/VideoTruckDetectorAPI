from ultralytics import YOLO

#model = YOLO(".//models//license-plate-v11.pt")
#results = model(".//images//J-20250818-FB87//J-20250818-FB87_evt12_vehicle.jpg", classes=[0])

model = YOLO("yolo11s.pt")
#results = model(".//images/J-20250818-D46C/J-20250818-D46C_evt13_frame.jpg")
results = model("C:/Users/marco/Desktop/Trabajo/Freelance/Fullmindtech/DetecciónCamiones/Repositorios/Video_3_first5000.mp4", classes=[7], save=True,project=r".\runs\detect",  # carpeta raíz
    name="video5000")

# Show results
results[0].show()