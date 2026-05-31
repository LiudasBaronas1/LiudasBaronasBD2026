import airsim, cv2, numpy as np, time, csv, os, random

# --- 1. KONFIGŪRACIJA ---
folder = "Tyrimas3"
frames_folder = f"{folder}/kadrai"
if not os.path.exists(frames_folder): os.makedirs(frames_folder)

client = airsim.MultirotorClient()
client.confirmConnection()

drones = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5", "Drone6"]

print("Ruošiamas scenarijus (pakilimas)...")
for d in drones:
    client.enableApiControl(True, d)
    client.armDisarm(True, d)
    client.takeoffAsync(vehicle_name=d)

time.sleep(5)

# --- 2. KAMEROS (Drone1) STABILIZAVIMAS ---
print("Nustatome stebėjimo tašką (X=-8, Z=-8)...")
ym = airsim.YawMode(is_rate=False, yaw_or_rate=0)
client.moveToPositionAsync(-8, 0, -8, 3, yaw_mode=ym, vehicle_name="Drone1").join()
cam_pose = airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(0, 0, 0))
client.simSetCameraPose("0", cam_pose, vehicle_name="Drone1")

# --- 3. APLINKOS NUSTATYMAI ---
client.simEnableWeather(True)
# Visiškas giedrumas
client.simSetWeatherParameter(airsim.WeatherParameter.Rain, 0.0)
client.simSetWeatherParameter(airsim.WeatherParameter.Fog, 0.0)
client.simSetWeatherParameter(airsim.WeatherParameter.Roadwetness, 0.0)
client.simSetWeatherParameter(airsim.WeatherParameter.Dust, 0.0)
client.simSetTimeOfDay(is_enabled=True, start_datetime="2026-05-10 12:00:00")

# CSV paruošimas
csv_file = open(f'{folder}/ground_truth_ideal.csv', 'w', newline='')
writer = csv.writer(csv_file)
header = ['frame_id']
for i in range(2, 7):
    header += [f'd{i}_min_x', f'd{i}_min_y', f'd{i}_max_x', f'd{i}_max_y']
writer.writerow(header)

def get_baseline_target(drone_index):
    x = random.uniform(12, 22)
    y_zones = {2: (-10, -7), 3: (-5, -2), 4: (0, 4), 5: (6, 10), 6: (11, 15)}
    y_min, y_max = y_zones[drone_index]
    y = random.uniform(y_min, y_max)
    z = random.uniform(-7.5, -8.5)
    return x, y, z


print("Pradedame etaloninių duomenų įrašymą...")
frame_id = 0
duration = 500 
start_time = time.time()

try:
    while time.time() - start_time < duration:
        loop_start = time.time()

        if frame_id % 50 == 0:
            client.rotateToYawAsync(0, vehicle_name="Drone1")
            client.hoverAsync(vehicle_name="Drone1")

        if frame_id % 30 == 0:
            for i in range(2, 7):
                tx, ty, tz = get_baseline_target(i)
                client.moveToPositionAsync(tx, ty, tz, 5, vehicle_name=f"Drone{i}")

        responses = client.simGetImages([airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)], "Drone1")
        if not responses: continue
        response = responses[0]
        
        img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img1d.reshape(response.height, response.width, 3), cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"{frames_folder}/frame_{frame_id:04d}.jpg", img_bgr)
        
        detections = client.simGetDetections("0", airsim.ImageType.Scene)
        frame_boxes = {f"Drone{i}": [None, None, None, None] for i in range(2, 7)}
        for det in detections:
            if det.name in frame_boxes:
                frame_boxes[det.name] = [det.box2D.min.x_val, det.box2D.min.y_val, det.box2D.max.x_val, det.box2D.max.y_val]
        
        row = [frame_id]
        for i in range(2, 7):
            row += frame_boxes[f"Drone{i}"]
        writer.writerow(row)

        print(f"Kadras: {frame_id} | Aptikta: {len(detections)}", end="\r")
        frame_id += 1
        
        time.sleep(max(0, 0.1 - (time.time() - loop_start)))

except Exception as e:
    print(f"\n Klaida: {e}")
finally:
    csv_file.close()
    print(f"\n Scenarijus baigtas. Kadrų: {frame_id}")