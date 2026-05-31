import airsim, cv2, numpy as np, time, csv, os, random

folder = "Tyrimas1"
frames_folder = f"{folder}/kadrai"
if not os.path.exists(frames_folder): os.makedirs(frames_folder)

client = airsim.MultirotorClient()
client.confirmConnection()

drones = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5", "Drone6"]

# 1. PAKILIMAS
print("Pakyla visas spiečius...")
for d in drones:
    client.enableApiControl(True, d)
    client.armDisarm(True, d)
    client.takeoffAsync(vehicle_name=d)

# Suteikiame laiko stabilizuotis
time.sleep(5)

# --- 2. KAMEROS (Drone1) NUSTATYMAS ---
print("📷 Nukreipiame kamerą į taikinių zoną...")
ym = airsim.YawMode(is_rate=False, yaw_or_rate=0)
client.moveToPositionAsync(0, 0, -5, 2, yaw_mode=ym, vehicle_name="Drone1").join()

# --- 3. KONFIGŪRACIJA ---
camera_name = "0"
image_type = airsim.ImageType.Scene
client.simSetDetectionFilterRadius(camera_name, image_type, 200 * 100)
client.simAddDetectionFilterMeshName(camera_name, image_type, "Drone*")

current_hour = 10 
client.simSetTimeOfDay(is_enabled=True, start_datetime=f"2026-05-09 {current_hour:02d}:00:00")

client.simSetWeatherParameter(airsim.WeatherParameter.Fog, 0.2)

csv_file = open(f'{folder}/ground_truth_v18.csv', 'w', newline='')
writer = csv.writer(csv_file)
header = ['frame_id', 'hour', 'fog_level']
for i in range(2, 7):
    header += [f'd{i}_min_x', f'd{i}_min_y', f'd{i}_max_x', f'd{i}_max_y']
writer.writerow(header)

def get_dynamic_target():
    return random.uniform(15, 45), random.uniform(-15, 15), random.uniform(-4, -18)

print("Pradedame dinamišką ir realistinį įrašymą...")
frame_id = 0
total_duration = 500 
start_time = time.time()

try:
    while time.time() - start_time < total_duration:
        loop_start = time.time()

        if frame_id % 100 == 0:
            current_hour = (current_hour + 1) % 24
            client.simSetTimeOfDay(is_enabled=True, start_datetime=f"2026-05-09 {current_hour:02d}:00:00")
            
            fog = random.uniform(0.1, 0.5)
            client.simSetWeatherParameter(airsim.WeatherParameter.Fog, fog)
            print(f"Laikas: {current_hour}:00 | Rūkas: {fog:.2f}")

        if frame_id % 30 == 0:
            for d in drones[1:]: 
                tx, ty, tz = get_dynamic_target()
                client.moveToPositionAsync(tx, ty, tz, random.uniform(5, 10), vehicle_name=d)

        # --- FIKSAVIMAS ---
        responses = client.simGetImages([airsim.ImageRequest(camera_name, image_type, False, False)], "Drone1")
        if not responses: continue
        response = responses[0]
        
        img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img1d.reshape(response.height, response.width, 3), cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"{frames_folder}/frame_{frame_id:04d}.jpg", img_bgr)
        
        detections = client.simGetDetections(camera_name, image_type)
        frame_boxes = {f"Drone{i}": [None, None, None, None] for i in range(2, 7)}
        
        for det in detections:
            if det.name in frame_boxes:
                frame_boxes[det.name] = [
                    det.box2D.min.x_val, det.box2D.min.y_val,
                    det.box2D.max.x_val, det.box2D.max.y_val
                ]
        
        row = [frame_id, current_hour, 0.2] 
        for i in range(2, 7):
            row += frame_boxes[f"Drone{i}"]
        writer.writerow(row)

        print(f"Kadras: {frame_id} | Aptikta: {len(detections)}", end="\r")
        frame_id += 1
        time.sleep(max(0, 0.1 - (time.time() - loop_start)))

except Exception as e: 
    print(f"\nKlaida: {e}")
finally:
    csv_file.close()
    print(f"\nBaigta. Kadrų skaičius: {frame_id}")