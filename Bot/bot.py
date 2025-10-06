import cv2 
import numpy as np
import mss
import pyautogui
import time
from math import atan2,degrees

# game window ka region
monitor = {
    "top": 50,
    "left": 50,
    "width": 900,
    "height": 900
}

car_template = cv2.imread("red_car_template.png", cv2.IMREAD_GRAYSCALE)
template_w, template_h = car_template.shape[::-1]

def press_gas(duration=0.05):
    pyautogui.keyDown('right')
    time.sleep(duration)
    pyautogui.keyUp('right')
    
def press_brake(duration=0.05):
    pyautogui.keyDown('left')
    time.sleep(duration)
    pyautogui.keyUp('left')
    
# while 1:
#     press_gas()
games = 0 
# screen capture and live feed
with mss.mss() as sct:
    print("Bot starting in 5 seconds... switch to game window")
    time.sleep(5)
    press_gas()
    counter = 0
    while True:
        frame = np.array(sct.grab(monitor))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        #  Template matching 
        res = cv2.matchTemplate(gray, car_template, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        # print("max val: ",max_val)
        if max_val < 0.4:
            # print("skipped due to in-accuracy in detecting car")
            continue
        car_x, car_y = max_loc

        #  Draw rectangle 
        cv2.rectangle(frame, (car_x, car_y),
                    (car_x + template_w, car_y + template_h),
                    (0, 255, 0), 2)

        #  Detect slope 
        ahead_area = gray[car_y + template_h - 5 : car_y + template_h + 25,
                        car_x : car_x + template_w]
        blurred = cv2.GaussianBlur(ahead_area,(3,3),0)
        edges = cv2.Canny(blurred,50, 150)
        ys, xs = np.where(edges > 0)
        slope_angle = 0
        if len(xs) > 1:
            try:
                m, b = np.polyfit(xs, ys, 1)
                slope_angle = degrees(atan2(-m, 1))
            except np.linalg.LinAlgError:
                slope_angle = 0
        else :
            slope_angle = 0

        #  Gas / Brake 
        # print("slope angle: ",slope_angle)
        if slope_angle > 15:
            # print("brake")
            press_brake(0.05)
        else:
            # print("gas")
            press_gas(0.05)

        # Check game over 
        game_over_region = gray[100:200, 400:500]
        white_text = np.mean(game_over_region)
        # print("white text value : ",white_text)
        if white_text < 75:
            games+=1
            print("games played : ",games)
            # print(game_over_region)
            print("pressing space and enter to continue the game")
            pyautogui.press('space')
            time.sleep(0.5)
            pyautogui.press('enter')
            time.sleep(1)

        cv2.imshow("Bot View", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        
    cv2.destroyAllWindows()
    print("bot stopped")