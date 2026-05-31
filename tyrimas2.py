import airsim, cv2, numpy as np, time, csv, os, random

# --- 1. KONFIGŪRACIJA ---
folder = "Tyrimas2"
frames_folder = f"{folder}/kadrai"
if not os.path.exists(frames_folder): os.makedirs(frames_folder)

client = airsim.MultirotorClient()
client.confirmConnection()

drones = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5", "Drone6"]

print("Ruošiamas spiečius (pakilimas)...")
for d in drones:
    client.enableApiControl(True, d)
    client.armDisarm(True, d)
    client.takeoffAsync(vehicle_name=d)

time.sleep(5)

# --- 2. KAMEROS (Drone1) NUSTATYMAS ---
print("📷 Nukreipiame Drone1 į stebėjimo tašką ir užfiksuojame Yaw...")
ym = airsim.YawMode(is_rate=False, yaw_or_rate=0)
client.moveToPositionAsync(0, 0, -8, 3, yaw_mode=ym, vehicle_name="Drone1").join()
print("Drone1 stabilizuotas akių lygyje.")

# --- 3. KONFIGŪRACIJA IR FILTRAI ---
camera_name = "0"
image_type = airsim.ImageType.Scene
client.simSetDetectionFilterRadius(camera_name, image_type, 200 * 100)
client.simAddDetectionFilterMeshName(camera_name, image_type, "Drone*")
client.simEnableWeather(True)

csv_file = open(f'{folder}/ground_truth_v21.csv', 'w', newline='')
writer = csv.writer(csv_file)
header = ['frame_id', 'hour', 'fog', 'rain', 'wetness', 'dust']
for i in range(2, 7):
    header += [f'd{i}_min_x', f'd{i}_min_y', f'd{i}_max_x', f'd{i}_max_y']
writer.writerow(header)

def get_safe_dynamic_target(drone_index):
    x = random.uniform(10, 28)
    y_zones = {2: (-12, -8), 3: (-6, -2), 4: (0, 5), 5: (7, 11), 6: (13, 17)}
    y_min, y_max = y_zones[drone_index]
    y = random.uniform(y_min, y_max)
    z = random.uniform(-6, -12) 
    return x, y, z

# --- 4. PAGRINDINIS CIKLAS ---
print("Pradedame masinį duomenų generavimą...")
frame_id = 0
current_hour = 10
total_duration = 500
start_time = time.time()

try:
    while time.time() - start_time < total_duration:
        loop_start = time.time()

        if frame_id % 100 == 0:
            current_hour = (current_hour + 1) % 24
            client.simSetTimeOfDay(is_enabled=True, start_datetime=f"2026-05-10 {current_hour:02d}:00:00")
            
            fog = random.uniform(0.01, 0.05)
            rain = random.choice([0.0, 0.0, 0.3, 0.6])
            wetness = 0.8 if rain > 0 else random.uniform(0.0, 0.2)
            dust = random.uniform(0.0, 0.1)
            
            client.simSetWeatherParameter(airsim.WeatherParameter.Fog, fog)
            client.simSetWeatherParameter(airsim.WeatherParameter.Rain, rain)
            client.simSetWeatherParameter(airsim.WeatherParameter.Roadwetness, wetness)
            client.simSetWeatherParameter(airsim.WeatherParameter.Dust, dust)
            
            client.hoverAsync(vehicle_name="Drone1")
            print(f"Statusas: {current_hour}:00 | Lietus: {rain:.1f} | Rūkas: {fog:.2f}")

        if frame_id % 30 == 0:
            for i in range(2, 7):
                tx, ty, tz = get_safe_dynamic_target(i)
                speed = random.uniform(4, 11)
                client.moveToPositionAsync(tx, ty, tz, speed, vehicle_name=f"Drone{i}")

        # --- VAIZDO IR DUOMENŲ FIKSAVIMAS ---
        responses = client.simGetImages([airsim.ImageRequest(camera_name, image_type, False, False)], "Drone1")
        if not responses or len(responses) == 0: continue
        response = responses[0]
        
        img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img1d.reshape(response.height, response.width, 3), cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"{frames_folder}/frame_{frame_id:04d}.jpg", img_bgr)
        
        detections = client.simGetDetections(camera_name, image_type)
        frame_boxes = {f"Drone{i}": [None, None, None, None] for i in range(2, 7)}
        for det in detections:
            if det.name in frame_boxes:
                frame_boxes[det.name] = [det.box2D.min.x_val, det.box2D.min.y_val, det.box2D.max.x_val, det.box2D.max.y_val]
        
        # Įrašome į CSV
        row = [frame_id, current_hour, rain, fog, wetness, dust] 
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
    print(f"\nDatasetas sėkmingai sugeneruotas: {folder}")