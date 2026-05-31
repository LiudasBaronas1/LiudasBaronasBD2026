import airsim, cv2, numpy as np, time, csv, os, random

# ==========================================================
# STULPO KONFIGŪRACIJA
# ==========================================================
STULPO_PLOTIS = 150.0   
STULPO_AUKSTIS = 500.0  
STULPO_X = 5.0         
# ==========================================================

folder = "Tyrimas5"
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

time.sleep(5)

# --- 2. OBJEKTO SPAWNINIMAS ---
print(f"Statome stulpą (Plotis: {STULPO_PLOTIS}, Aukštis: {STULPO_AUKSTIS})...")
obstacle_name = "DinaminisStulpas"
pose = airsim.Pose(airsim.Vector3r(STULPO_X, 0, -10), airsim.to_quaternion(0, 0, 0))
scale = airsim.Vector3r(STULPO_PLOTIS, STULPO_PLOTIS, STULPO_AUKSTIS)

try:
    client.simSpawnObject(obstacle_name, "Cylinder", pose, scale)
    print("Stulpas pastatytas.")
except Exception as e:
    print(f"Klaida: {e}")

# --- 3. KAMEROS (Drone1) NUSTATYMAS ---
print("Nustatome stebėjimo tašką (Drone1)...")
ym = airsim.YawMode(is_rate=False, yaw_or_rate=0)
client.moveToPositionAsync(-15, 0, -10, 3, yaw_mode=ym, vehicle_name="Drone1").join()
client.simSetCameraPose("0", airsim.Pose(airsim.Vector3r(0,0,0), airsim.to_quaternion(0,0,0)), "Drone1")

# --- 4. DUOMENŲ FIKSAVIMAS ---
csv_file = open(f'{folder}/ground_truth_static.csv', 'w', newline='')
writer = csv.writer(csv_file)
header = ['frame_id']
for i in range(2, 7):
    header += [f'd{i}_min_x', f'd{i}_min_y', f'd{i}_max_x', f'd{i}_max_y']
writer.writerow(header)

def get_swarm_target(to_right):
    x = 20.0 
    y = 25 if to_right else -25
    z = random.uniform(-8, -12)
    return x, y, z

print("Pradedame filmavimą. Dronai skraido UŽ stulpo.")
frame_id = 0
duration = 600 
start_time = time.time()
to_right = True

try:
    while time.time() - start_time < duration:
        loop_start = time.time()

        if frame_id % 40 == 0:
            to_right = not to_right
            for i in range(2, 7):
                tx, ty, tz = get_swarm_target(to_right)
                client.moveToPositionAsync(tx, ty + random.uniform(-2,2), tz, random.uniform(5, 8), vehicle_name=f"Drone{i}")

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
        for i in range(2, 7): row += frame_boxes[f"Drone{i}"]
        writer.writerow(row)

        print(f"Kadras: {frame_id} | Matomi: {len(detections)}/5", end="\r")
        frame_id += 1
        time.sleep(max(0, 0.1 - (time.time() - loop_start)))

except Exception as e:
    print(f"\n Klaida: {e}")
finally:
    client.simDestroyObject(obstacle_name)
    csv_file.close()
    print(f"\n Darbas baigtas. Stulpas pašalintas.")