import airsim, cv2, numpy as np, time, csv, os, random

# --- 1. KONFIGŪRACIJA ---
folder = "Tyrimas8"
frames_folder = f"{folder}/kadrai"
if not os.path.exists(frames_folder): os.makedirs(frames_folder)

client = airsim.MultirotorClient()
client.confirmConnection()

drones = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5", "Drone6"]

print("Ruošiamas spiečius...")
for d in drones:
    client.enableApiControl(True, d)
    client.armDisarm(True, d)
    client.takeoffAsync(vehicle_name=d)

time.sleep(5)

# --- 2. FILTRŲ IR SPINDULIO NUSTATYMAS ---
camera_name = "0"
image_type = airsim.ImageType.Scene

client.simSetDetectionFilterRadius(camera_name, image_type, 200 * 100)
client.simAddDetectionFilterMeshName(camera_name, image_type, "Drone*")

def reset_camera_drone(z_level=-15):
    print(f"Perkeliame kamerą į aukštį: {z_level}")
    ym = airsim.YawMode(is_rate=False, yaw_or_rate=0)
    client.moveToPositionAsync(-20, 0, z_level, 3, yaw_mode=ym, vehicle_name="Drone1").join()

reset_camera_drone()

# --- 3. CSV ---
client.simEnableWeather(True)
csv_file = open(f'{folder}/ground_truth_omni.csv', 'w', newline='')
writer = csv.writer(csv_file)
header = ['frame_id', 'dist_zone', 'weather_mood']
for i in range(2, 7): header += [f'd{i}_min_x', f'd{i}_min_y', f'd{i}_max_x', f'd{i}_max_y']
writer.writerow(header)

def set_random_atmosphere():
    moods = ["DAY", "NIGHT", "STORM", "FOGGY"]
    m = random.choice(moods)
    h, r, f = (12, 0, 0)
    if m == "DAY": h, r, f = random.randint(10, 16), 0.0, 0.0
    elif m == "NIGHT": h, r, f = 21, 0.0, 0.02
    elif m == "STORM": h, r, f = 14, 0.7, 0.1
    else: h, r, f = 8, 0.0, 0.2 
    
    client.simSetTimeOfDay(is_enabled=True, start_datetime=f"2026-05-10 {h:02d}:00:00")
    client.simSetWeatherParameter(airsim.WeatherParameter.Rain, r)
    client.simSetWeatherParameter(airsim.WeatherParameter.Fog, f)
    return m

def get_target_by_zone(zone):
    if zone == "NEAR": x, y = random.uniform(8, 18), random.uniform(-10, 10)
    elif zone == "MID": x, y = random.uniform(25, 45), random.uniform(-25, 25)
    else: x, y = random.uniform(55, 90), random.uniform(-40, 40)
    
    z = random.uniform(-10, -30) 
    return x, y, z

# --- 4. CIKLAS ---
frame_id = 0
total_duration = 1000 
start_time = time.time()
current_zone = "NEAR" 
current_mood = "DAY"

try:
    while frame_id < 3000: 
        loop_start = time.time()

        if frame_id % 200 == 0:
            current_zone = random.choice(["NEAR", "MID", "FAR"])
            current_mood = set_random_atmosphere()
            print(f"\n Zona: {current_zone} | Oras: {current_mood}")

        if frame_id % 40 == 0:
            for i in range(2, 7):
                tx, ty, tz = get_target_by_zone(current_zone)
                client.moveToPositionAsync(tx, ty, tz, random.uniform(5, 12), vehicle_name=f"Drone{i}")

        responses = client.simGetImages([airsim.ImageRequest("0", image_type, False, False)], "Drone1")
        if not responses or len(responses) == 0: continue
        response = responses[0]
        
        img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img1d.reshape(response.height, response.width, 3), cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"{frames_folder}/frame_{frame_id:04d}.jpg", img_bgr)
        
        detections = client.simGetDetections(camera_name, image_type)
        
        frame_boxes = {f"Drone{i}": ["", "", "", ""] for i in range(2, 7)}
        
        for det in detections:
            if det.name in frame_boxes:
                frame_boxes[det.name] = [
                    round(det.box2D.min.x_val, 1), round(det.box2D.min.y_val, 1),
                    round(det.box2D.max.x_val, 1), round(det.box2D.max.y_val, 1)
                ]
        
        row = [frame_id, current_zone, current_mood]
        for i in range(2, 7): row += frame_boxes[f"Drone{i}"]
        writer.writerow(row)

        print(f"Kadras: {frame_id} | Aptikta: {len(detections)}/5", end="\r")
        frame_id += 1
        time.sleep(max(0, 0.05 - (time.time() - loop_start)))

except Exception as e: print(f"\nKlaida: {e}")
finally:
    csv_file.close()
    print(f"\nBaigta")