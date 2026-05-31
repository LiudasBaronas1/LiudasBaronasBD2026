import airsim, cv2, numpy as np, time, csv, os, random

# --- 1. KONFIGŪRACIJA ---
folder = "Tyrimas4"
frames_folder = f"{folder}/kadrai"
if not os.path.exists(frames_folder): os.makedirs(frames_folder)

client = airsim.MultirotorClient()
client.confirmConnection()

drones = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5", "Drone6"]

print("Pakyla visas spiečius...")
for d in drones:
    client.enableApiControl(True, d)
    client.armDisarm(True, d)
    client.takeoffAsync(vehicle_name=d)

time.sleep(8)

# --- 2. KAMEROS (Drone1) NUSTATYMAS  ---
print("Nukreipiame kamerą (Drone1) į taikinius...")
ym = airsim.YawMode(is_rate=False, yaw_or_rate=0)
client.moveToPositionAsync(-15, 0, -10, 3, yaw_mode=ym, vehicle_name="Drone1").join()

cam_pose = airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(0, 0, 0))
client.simSetCameraPose("0", cam_pose, vehicle_name="Drone1")

print("Kamera paruošta. Pradedame spiečiaus formavimą.")

offsets = {
    "Drone2": (0, 0, 0),    # Centras
    "Drone3": (2, 3, 1),    # Šonas
    "Drone4": (2, -3, -1),  # Kitas šonas
    "Drone5": (-2, 3, -1),
    "Drone6": (-2, -3, 1)
}

client.simEnableWeather(True)
csv_file = open(f'{folder}/ground_truth_swarm.csv', 'w', newline='')
writer = csv.writer(csv_file)
header = ['frame_id']
for i in range(2, 7):
    header += [f'd{i}_min_x', f'd{i}_min_y', f'd{i}_max_x', f'd{i}_max_y']
writer.writerow(header)

def move_swarm_sync(center_x, center_y, center_z, speed):
    """Priverčia visus dronus judėti į naują vietą vienu metu"""
    for d_name, offset in offsets.items():
        tx = center_x + offset[0]
        ty = center_y + offset[1]
        tz = center_z + offset[2]
        client.moveToPositionAsync(tx, ty, tz, speed, vehicle_name=d_name)

# --- 4. PAGRINDINIS CIKLAS ---
print("Įrašymas prasidėjo...")
frame_id = 0
duration = 600 
start_time = time.time()

try:
    while time.time() - start_time < duration:
        loop_start = time.time()

        if frame_id % 40 == 0:
            target_x = random.uniform(10, 25)
            target_y = random.uniform(-6, 6)
            target_z = random.uniform(-8, -12)
            move_swarm_sync(target_x, target_y, target_z, 5.0)
            print(f"Spiečius juda į: X={target_x:.1f}, Y={target_y:.1f}")

        responses = client.simGetImages([airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)], "Drone1")
        if not responses or len(responses) == 0: continue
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
    print(f"\n Baigta. Kadrų: {frame_id}")