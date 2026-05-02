import cv2
import os


# Ввод данных
class_name = input("Enter class name (or 'q' to quit): ")
if class_name == 'q':
    exit()

num_images = int(input("Enter number of images to capture: "))

# Создаем папку для класса
class_dir = f'data/{class_name}'
if not os.path.exists(class_dir):
    os.makedirs(class_dir)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Ошибка: не могу открыть камеру")
    exit()

print(f"Сбор данных для класса '{class_name}'")
print("Нажимайте 'пробел' для сохранения кадра")
print("Нажмите 'q' для выхода")

count = 0
while count < num_images:
    ret, frame = cap.read()
    
    frame = cv2.flip(frame, 1)

    cv2.imshow('frame', frame)
    

    key = cv2.waitKey(1) & 0xFF
    
    if key == ord(' '):  
        img_path = f'{class_dir}/{count}.jpg'
        cv2.imwrite(img_path, frame)
        print(f"Сохранено: {img_path}")
        count += 1
    elif key == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()
print("Готово")