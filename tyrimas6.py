import airsim, cv2, numpy as np, time, csv, os, random

# --- 1. KONFIGŪRACIJA ---
folder = "Tyrimas6"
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

# --- 2. DETEKCIJOS FILTRŲ NUSTATYMAS ---
camera_name = "0"
image_type = airsim.ImageType.Scene

client.simSetDetectionFilterRadius(camera_name, image_type, 150 * 100)
client.simAddDetectionFilterMeshName(camera_name, image_type, "Drone*")

# --- 3. KAMEROS (Drone1) NUSTATYMAS ---
print("Nustatome Drone1 stebėjimo tašką...")
ym = airsim.YawMode(is_rate=False, yaw_or_rate=0)
client.moveToPositionAsync(-15, 0, -10, 3, yaw_mode=ym, vehicle_name="Drone1").join()
client.simSetCameraPose("0", airsim.Pose(airsim.Vector3r(0,0,0), airsim.to_quaternion(0,0,0)), "Drone1")

# --- 4. CSV  ---
client.simEnableWeather(True)
csv_file = open(f'{folder}/ground_truth_extreme.csv', 'w', newline='')
writer = csv.writer(csv_file)
header = ['frame_id', 'time', 'rain', 'fog', 'dust']
for i in range(2, 7): header += [f'd{i}_min_x', f'd{i}_min_y', f'd{i}_max_x', f'd{i}_max_y']
writer.writerow(header)

def set_atmosphere(mood):
    if mood == "SUNNY":
        h, r, f, d = 12, 0.0, 0.0, 0.0
        msg = "Giedra diena"
    elif mood == "STORM":
        h, r, f, d = 15, 0.7, 0.1, 0.1
        msg = "Audra"
    elif mood == "FOGGY":
        h, r, f, d = 8, 0.1, 0.35, 0.05
        msg = "Rytinis rūkas"
    else: # DEEP_NIGHT
        h, r, f, d = 21, 0.1, 0.05, 0.1
        msg = "Sutemos"
    
    client.simSetTimeOfDay(is_enabled=True, start_datetime=f"2026-05-10 {h:02d}:00:00")
    client.simSetWeatherParameter(airsim.WeatherParameter.Rain, r)
    client.simSetWeatherParameter(airsim.WeatherParameter.Fog, f)
    client.simSetWeatherParameter(airsim.WeatherParameter.Dust, d)
    return h, r, f, d, msg

# --- 5. PAGRINDINIS CIKLAS ---
print("Pradedame įrašymą")
frame_id = 0
total_duration = 600 
start_time = time.time()
cur = (12, 0, 0, 0)

try:
    while frame_id < 2000: 
        loop_start = time.time()

        if frame_id % 150 == 0:
            mood = random.choice(["SUNNY", "STORM", "FOGGY", "NIGHT"])
            h, r, f, d, msg = set_atmosphere(mood)
            cur = (h, r, f, d)
            print(f"\n {msg}")

        if frame_id % 40 == 0:
            for i in range(2, 7):
                tx, ty, tz = random.uniform(5, 30), random.uniform(-15, 15), random.uniform(-5, -15)
                client.moveToPositionAsync(tx, ty, tz, random.uniform(5, 12), vehicle_name=f"Drone{i}")

        responses = client.simGetImages([airsim.ImageRequest("0", image_type, False, False)], "Drone1")
        if not responses: continue
        response = responses[0]
        
        img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img1d.reshape(response.height, response.width, 3), cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"{frames_folder}/frame_{frame_id:04d}.jpg", img_bgr)
        
        detections = client.simGetDetections("0", image_type)
        frame_boxes = {f"Drone{i}": ["", "", "", ""] for i in range(2, 7)}
        
        for det in detections:
            if det.name in frame_boxes:
                frame_boxes[det.name] = [
                    round(det.box2D.min.x_val, 1), round(det.box2D.min.y_val, 1),
                    round(det.box2D.max.x_val, 1), round(det.box2D.max.y_val, 1)
                ]
        
        row = [frame_id, cur[0], cur[1], cur[2], cur[3]]
        for i in range(2, 7): row += frame_boxes[f"Drone{i}"]
        writer.writerow(row)

        print(f"Kadras: {frame_id} | Aptikta: {len(detections)}/5", end="\r")
        frame_id += 1
        time.sleep(max(0, 0.05 - (time.time() - loop_start)))

except Exception as e: print(f"\n Klaida: {e}")
finally:
    csv_file.close()
    print(f"\n Darbas baigtas. Surinkta: {frame_id} kadrų.")