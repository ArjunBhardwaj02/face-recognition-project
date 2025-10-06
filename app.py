import random
from flask import Flask, render_template, request, url_for, flash, redirect
from flask_mysqldb import MySQL
import MySQLdb.cursors
import face_recognition
import cv2
import os
import pickle
import numpy as np
from werkzeug.utils import secure_filename
import time
from scipy.spatial import distance as dist

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# MySQL Config
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'root'
app.config['MYSQL_DB'] = 'face_app'

# File upload config
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

mysql = MySQL(app)

# Create folders
image_dir = "static/faces"
upload_dir = "static/uploads"
os.makedirs(image_dir, exist_ok=True)
os.makedirs(upload_dir, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def focus_window():
    """Function to bring the OpenCV window to front with animation effect"""
    try:
        import win32gui
        import win32con
        
        def enum_handler(hwnd, lParam):
            if win32gui.IsWindowVisible(hwnd):
                window_text = win32gui.GetWindowText(hwnd)
                if 'Face Capture' in window_text or 'Update Face' in window_text or 'Face Search' in window_text:
                    # Bring window to front
                    win32gui.SetForegroundWindow(hwnd)
                    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                    return False
            return True
        
        win32gui.EnumWindows(enum_handler, None)
    except ImportError:
        # If win32gui is not available, try alternative method
        try:
            import tkinter as tk
            root = tk.Tk()
            root.withdraw()
            root.lift()
            root.attributes('-topmost', True)
            root.destroy()
        except:
            pass

def create_animated_window(title, width=640, height=480):
    """Create an animated capture window"""
    # Create window with animation effect
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, width, height)
    
    # Try to position window and bring to front
    try:
        cv2.moveWindow(title, 100, 100)
        focus_window()
    except:
        pass
    
    return title

def enhance_image_quality(frame):
    """Enhance image quality for better face detection in various lighting conditions"""
    # Convert to LAB color space for better lighting adjustment
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    
    # Merge channels back
    enhanced_lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    
    # Additional noise reduction
    enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
    
    return enhanced

def detect_faces_multi_model(rgb_frame):
    """Use multiple models and techniques for better face detection"""
    face_locations = []
    
    # Try HOG model first (faster)
    faces_hog = face_recognition.face_locations(rgb_frame, model="hog")
    # faces_hog = face_recognition.face_locations(rgb_frame, model="hog", number_of_times_to_upsample=1)
    if faces_hog:
        face_locations.extend(faces_hog)
    
    # If no faces found with HOG, try CNN model (more accurate but slower)
    if not face_locations:
        try:
            faces_cnn = face_recognition.face_locations(rgb_frame, model="hog")  #change made here
            # faces_cnn = face_recognition.face_locations(rgb_frame, model="hog", number_of_times_to_upsample=1)  #change made here
            if faces_cnn:
                face_locations.extend(faces_cnn)
        except:
            pass  # CNN model might not be available
    
    # If still no faces, try with different upsampling
    if not face_locations:
        faces_hog_up = face_recognition.face_locations(rgb_frame, model="hog")
        # faces_hog_up = face_recognition.face_locations(rgb_frame, model="hog", number_of_times_to_upsample=2)
        if faces_hog_up:
            face_locations.extend(faces_hog_up)
    
    return face_locations

#-----Liveness Helping Functions------
def eye_aspect_ratio(eye_points):
    """Calculate Eye Aspect Ratio for blink detection"""
    if len(eye_points) < 6:
        return 0.0
    A = dist.euclidean(eye_points[1], eye_points[5])
    B = dist.euclidean(eye_points[2], eye_points[4])
    C = dist.euclidean(eye_points[0], eye_points[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def get_eye_landmarks(landmarks, side):
    return landmarks.get(side, [])

def get_nose_point(landmarks):
    pts = landmarks.get('nose_tip', [])
    if not pts:
        return None
    x = int(sum([p[0] for p in pts]) / len(pts))
    y = int(sum([p[1] for p in pts]) / len(pts))
    return (x, y)

def process_image_for_encoding(image_path_or_frame, is_file=False):
    """Process image from file or camera frame for face encoding with enhanced detection"""
    try:
        if is_file:
            # Load image from file
            frame = cv2.imread(image_path_or_frame)
            if frame is None:
                return "Could not load image file", False, None
        else:
            frame = image_path_or_frame
        
        # Enhance image quality for better face detection
        enhanced_frame = enhance_image_quality(frame)
        
        # Convert to RGB
        rgb = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
        
        # Use enhanced face detection
        faces = detect_faces_multi_model(rgb)
        
        # If no faces found in enhanced image, try original
        if not faces:
            rgb_orig = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = detect_faces_multi_model(rgb_orig)
            rgb = rgb_orig  # Use original for encoding
        
        if len(faces) == 0:
            return "No face detected. Please ensure your face is visible in the image", False, None
        
        # If multiple faces, use the largest one
        if len(faces) > 1:
            face_areas = [(bottom-top)*(right-left) for top, right, bottom, left in faces]
            largest_idx = face_areas.index(max(face_areas))
            faces = [faces[largest_idx]]
        
        # Get face encodings with multiple attempts for robustness
        encodings = face_recognition.face_encodings(rgb, faces, num_jitters=2)
        if not encodings:
            # Try with different parameters
            encodings = face_recognition.face_encodings(rgb, faces, num_jitters=1, model='large')
            if not encodings:
                return "Could not generate face encoding. Please try a clearer image", False, None
        
        encoding = encodings[0]
        return "Face processed successfully", True, encoding
        
    except Exception as e:
        return f"Error processing image: {str(e)}", False, None

def save_face_encoding(user_id, source, is_file=False):
    """Save face encoding from camera or uploaded file"""
    try:
        msg, success, encoding = process_image_for_encoding(source, is_file)
        
        if not success:
            return msg, False
        
        encoding_str = pickle.dumps(encoding)
        
        # Save image to faces directory
        if is_file:
            # Copy uploaded file to faces directory
            frame = cv2.imread(source)
            img_path = os.path.join(image_dir, f"user_{user_id}.jpg")
            cv2.imwrite(img_path, frame)
        else:
            # Save camera frame
            img_path = os.path.join(image_dir, f"user_{user_id}.jpg")
            cv2.imwrite(img_path, source)
        
        # Save to database
        cursor = mysql.connection.cursor()
        cursor.execute("UPDATE users SET face_encoding = %s WHERE id = %s", (encoding_str, user_id))
        mysql.connection.commit()
        
        return "Face captured and saved successfully", True
        
    except Exception as e:
        return f"Error saving face encoding: {str(e)}", False

def update_face_encoding(user_id, source, is_file=False):
    """Update existing user's face encoding"""
    try:
        # First check if user exists
        cursor = mysql.connection.cursor()
        cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))
        user = cursor.fetchone()
        
        if not user:
            return "User ID not found. Please check the ID and try again.", False
        
        msg, success, encoding = process_image_for_encoding(source, is_file)
        
        if not success:
            return msg, False
        
        encoding_str = pickle.dumps(encoding)
        
        # Save image to faces directory
        if is_file:
            frame = cv2.imread(source)
            img_path = os.path.join(image_dir, f"user_{user_id}.jpg")
            cv2.imwrite(img_path, frame)
        else:
            img_path = os.path.join(image_dir, f"user_{user_id}.jpg")
            cv2.imwrite(img_path, source)
        
        # Update face encoding in database
        cursor.execute("UPDATE users SET face_encoding = %s WHERE id = %s", (encoding_str, user_id))
        mysql.connection.commit()
        
        return f"Face image updated successfully for User ID {user_id}", True
        
    except Exception as e:
        return f"Error updating face encoding: {str(e)}", False

def search_face_encoding(source, is_file=False, tolerance=0.55):        #change made here
    """Search for face encoding in database with enhanced detection"""
    try:
        msg, success, encoding = process_image_for_encoding(source, is_file)
        
        if not success:
            return msg, False, None
        
        probe_encoding = encoding
        
        # Search in database
        cursor = mysql.connection.cursor()
        cursor.execute('SELECT id, name, email, face_encoding FROM users WHERE face_encoding IS NOT NULL')
        rows = cursor.fetchall()

        if not rows:
            return "No Users in the database", False, None
        
        known_encodings = []
        id_map = []
        for row in rows:
            uid, uname, uemail, enc_blob = row[0], row[1], row[2], row[3]
            if not enc_blob:
                continue
            try:
                stored_enc = pickle.loads(enc_blob)
                known_encodings.append(stored_enc)
                id_map.append((uid, uname, uemail))
            except Exception:
                continue
                
        if not known_encodings:
            return 'No valid Encoding in DB', False, None
        
        # Compute distances with slightly higher tolerance for flexibility
        distances = face_recognition.face_distance(known_encodings, probe_encoding)
        matches_bool = distances <= tolerance

        if matches_bool.any():
            # Select best match among those that passed tolerance
            matched_indices = np.where(matches_bool)[0].tolist()
            # Pick one with smallest distance (most similar)
            best_idx = min(matched_indices, key=lambda i: float(distances[i]))
            best_dist = float(distances[best_idx])
            uid, uname, uemail = id_map[best_idx]
            # Look for stored image
            stored_img_path = os.path.join(image_dir, f'user_{uid}.jpg')
            if not os.path.exists(stored_img_path):
                stored_img_path = None
            return f"Match found (dist={best_dist:.4f})", True, (uid, uname, uemail, best_dist, stored_img_path)
        else:
            best_idx = int(np.argmin(distances))
            best_dist = float(distances[best_idx])
            candidate = id_map[best_idx]
            return f"No match. Closest id={candidate[0]} dist={best_dist:.4f}", False, None
        
    except Exception as e:
        return f"Error in search_face_encoding: {e}", False, None

def perform_liveness_check(cap, window_title):
    """Perform liveness check with only left, right, up movements (no blink detection)"""
    CAPTURE_DURATION = 10.0  # Reduced since no blink needed
    MOVEMENT_THRESHOLD_PIXELS = 15  # Slightly higher for easier detection
    PROMPTS_REQUIRED = 2  # Left, Right, Up movements
    PROMPT_DISPLAY_TIME = 2.0

    # Movement actions to display
    PROMPT_ACTIONS = ['look_left', 'look_right', 'look_up']
    prompt_to_check = PROMPT_ACTIONS.copy()
    random.shuffle(prompt_to_check)
    prompts_status = {p: False for p in prompt_to_check}
    
    # Variables
    baseline_nose = None
    face_missing = False
    current_prompt_idx = 0
    prompt_display_start = None
    captured_frame = None
    baseline_set_frames = 0
    BASELINE_FRAMES_NEEDED = 8  # Reduced for faster calibration
    
    time_started = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed")
                cv2.destroyAllWindows()
                return False, 'Failed to capture frame from camera', None
                
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Store a copy of the current frame for potential capture
            current_frame = frame.copy()
            
            # Enhance frame for better detection
            enhanced_frame = enhance_image_quality(frame)
            rgb = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
            
            # Use enhanced face detection
            face_locations = detect_faces_multi_model(rgb)
            
            # If no faces in enhanced, try original
            if not face_locations:
                rgb_orig = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_locations = detect_faces_multi_model(rgb_orig)
                rgb = rgb_orig  # Use original for landmark detection

            if not face_locations:
                face_missing = True
                baseline_nose = None
                baseline_set_frames = 0
                cv2.putText(frame, "Position your face in the camera", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
                cv2.putText(frame, "Face detection is automatic", (50, 80), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
                cv2.imshow(window_title, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    cv2.destroyAllWindows()
                    return False, "Liveness check cancelled", None
                continue

            # Face found, reset parameters if face was missing
            if face_missing:
                print("Face detected, starting liveness check...")
                time_started = time.time()
                prompts_status = {p: False for p in prompt_to_check}
                current_prompt_idx = 0
                prompt_display_start = None
                face_missing = False
                baseline_nose = None
                baseline_set_frames = 0
            
            # Use largest face
            face_areas = [(bottom-top)*(right-left) for top, right, bottom, left in face_locations]
            largest_face_idx = face_areas.index(max(face_areas))
            top, right, bottom, left = face_locations[largest_face_idx]
            
            # Draw face rectangle
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            
            # Get face landmarks
            landmarks_list = face_recognition.face_landmarks(rgb, [face_locations[largest_face_idx]])
            if not landmarks_list:
                cv2.imshow(window_title, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    cv2.destroyAllWindows()
                    return False, 'Liveness check cancelled', None
                continue
                
            landmarks = landmarks_list[0]

            # ===== NOSE TRACKING FOR MOVEMENTS =====
            nose_point = get_nose_point(landmarks)
            if nose_point:
                if baseline_nose is None:
                    baseline_nose = nose_point
                    baseline_set_frames = 1
                elif baseline_set_frames < BASELINE_FRAMES_NEEDED:
                    baseline_nose = (
                        int((baseline_nose[0] * baseline_set_frames + nose_point[0]) / (baseline_set_frames + 1)),
                        int((baseline_nose[1] * baseline_set_frames + nose_point[1]) / (baseline_set_frames + 1))
                    )
                    baseline_set_frames += 1
                    if baseline_set_frames >= BASELINE_FRAMES_NEEDED:
                        print(f"Baseline established at: {baseline_nose}")

            elapsed = time.time() - time_started
            
            # Show current status
            status_y = 30
            cv2.putText(frame, f"Liveness Check: {elapsed:.1f}/{CAPTURE_DURATION:.1f}s", 
                       (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show completed actions
            completed_actions = sum(1 for v in prompts_status.values() if v)
            cv2.putText(frame, f"Completed: {completed_actions}/{PROMPTS_REQUIRED}", 
                       (10, status_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Handle current prompt
            if current_prompt_idx < len(prompt_to_check) and baseline_set_frames >= BASELINE_FRAMES_NEEDED:
                action_prompt = prompt_to_check[current_prompt_idx]
                prompt_text = action_prompt.replace('_', ' ').upper()
                
                prompt_color = (0, 255, 0) if prompts_status[action_prompt] else (0, 255, 255)
                cv2.putText(frame, f"ACTION: {prompt_text}", 
                           (10, status_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, prompt_color, 2)

                if prompt_display_start is None:
                    prompt_display_start = time.time()
                    print(f"Showing prompt: {action_prompt}")
                
                # Check movement compliance
                if baseline_nose and nose_point:
                    dx = nose_point[0] - baseline_nose[0]
                    dy = nose_point[1] - baseline_nose[1]
                    
                    cv2.putText(frame, f"Movement: dx={dx}, dy={dy}", 
                               (10, status_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                    
                    movement_detected = False
                    if action_prompt == 'look_left' and dx < -MOVEMENT_THRESHOLD_PIXELS:
                        prompts_status[action_prompt] = True
                        movement_detected = True
                        print(f"Left movement detected! dx={dx}")
                    elif action_prompt == 'look_right' and dx > MOVEMENT_THRESHOLD_PIXELS:
                        prompts_status[action_prompt] = True
                        movement_detected = True
                        print(f"Right movement detected! dx={dx}")
                    elif action_prompt == 'look_up' and dy < -MOVEMENT_THRESHOLD_PIXELS:
                        prompts_status[action_prompt] = True
                        movement_detected = True
                        print(f"Up movement detected! dy={dy}")
                    
                    if movement_detected:
                        cv2.putText(frame, f"{prompt_text} - COMPLETED!", 
                                   (10, status_y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Move to next prompt
                if (time.time() - prompt_display_start > PROMPT_DISPLAY_TIME or 
                    prompts_status.get(action_prompt, False)):
                    current_prompt_idx += 1
                    prompt_display_start = None
                    print(f"Moving to next prompt. Status: {prompts_status}")
            else:
                if baseline_set_frames < BASELINE_FRAMES_NEEDED:
                    cv2.putText(frame, "Calibrating position...", 
                               (10, status_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                else:
                    remaining = int(max(0, CAPTURE_DURATION - elapsed))
                    cv2.putText(frame, f"Complete movements... {remaining}s left", 
                               (10, status_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    
                    incomplete_actions = [action.replace('_', ' ').upper() 
                                        for action, completed in prompts_status.items() if not completed]
                    if incomplete_actions:
                        cv2.putText(frame, f"Need: {', '.join(incomplete_actions)}", 
                                   (10, status_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show completion indicators
            action_status_y = frame.shape[0] - 80
            for i, (action, completed) in enumerate(prompts_status.items()):
                color = (0, 255, 0) if completed else (0, 0, 255)
                status_text = f"{action.replace('_', ' ').upper()}: {'✓' if completed else '✗'}"
                cv2.putText(frame, status_text, (10, action_status_y + i * 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            cv2.imshow(window_title, frame)
            
            # Check for early success (all movements done)
            if sum(1 for v in prompts_status.values() if v) >= PROMPTS_REQUIRED:
                captured_frame = current_frame
                cv2.destroyAllWindows()
                return True, f"Liveness check passed - all movements completed", captured_frame
            
            # Check for timeout
            if elapsed >= CAPTURE_DURATION:
                passed_actions = sum(1 for v in prompts_status.values() if v)
                
                print(f"Final check - Completed: {passed_actions}/{PROMPTS_REQUIRED}")
                
                if passed_actions >= PROMPTS_REQUIRED:
                    captured_frame = current_frame
                    cv2.destroyAllWindows()
                    return True, f"Liveness check passed - all movements completed", captured_frame
                else:
                    remaining_actions = [action for action, completed in prompts_status.items() if not completed]
                    cv2.destroyAllWindows()
                    return False, f"Liveness check failed: missing {', '.join(remaining_actions)}", None
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cv2.destroyAllWindows()
                return False, "Liveness check cancelled", None
                
    except Exception as e:
        print(f"Exception in liveness check: {e}")
        cv2.destroyAllWindows()
        return False, f"Liveness check error: {str(e)}", None
    
    
@app.route('/', methods=['GET', 'POST'])
def index():
    msg = ''
    form_data = {'id': '', 'name': '', 'email': ''}
    
    # Check if update_id is passed from search page
    if request.method == 'GET' and request.args.get('update_id'):
        form_data['update_id'] = request.args.get('update_id')

    if request.method == 'POST':
        action = request.form.get('action')
        cursor = mysql.connection.cursor()

        if action == 'add':
            name = request.form.get('name', '')
            email = request.form.get('email', '')
            form_data = {'id': '', 'name': name, 'email': email}
            
            if not name or not email:
                msg = "Please fill in both name and email fields"
                return render_template('index.html', msg=msg, form_data=form_data)
            
            try:
                cursor.execute("INSERT INTO users (name, email) VALUES (%s, %s)", (name, email))
                mysql.connection.commit()
                cursor.execute("SELECT LAST_INSERT_ID()")
                user_id = cursor.fetchone()[0]
                msg = f"User added successfully with ID {user_id}. You can now capture face image."
                form_data['id'] = user_id
            except Exception as e:
                msg = f"Error inserting user: {e}"

        elif action == 'capture_camera':
            user_id = request.form.get('id')
            name = request.form.get('name', '')
            email = request.form.get('email', '')
            form_data = {'id': user_id, 'name': name, 'email': email}
            
            if not user_id:
                msg = "User ID is required for face capture"
                return render_template('index.html', msg=msg, form_data=form_data)
            
            try:
                cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))
                user = cursor.fetchone()
                if not user:
                    msg = "User ID not found. Please add user first."
                else:
                    cap = cv2.VideoCapture(0)
                    if not cap.isOpened():
                        msg = "Error: Could not access camera"
                    else:
                        window_title = create_animated_window('Face Capture - Press "c" to capture, "q" to cancel', 800, 600)
                        
                        # Animation effect - fade in
                        for alpha in range(0, 100, 5):
                            ret, frame = cap.read()
                            if ret:
                                # Add overlay with instructions
                                overlay = frame.copy()
                                cv2.rectangle(overlay, (50, 50), (frame.shape[1]-50, 150), (0, 0, 0), -1)
                                cv2.addWeighted(frame, 0.7, overlay, 0.3, 0, frame)
                                
                                cv2.putText(frame, "Position yourself comfortably", (60, 80), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                                cv2.putText(frame, "Press 'C' to capture, 'Q' to cancel", (60, 110), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                                
                                cv2.imshow(window_title, frame)
                                cv2.waitKey(50)
                        
                        while True:
                            ret, frame = cap.read()
                            if not ret:
                                msg = 'Failed to grab frame from camera'
                                break
                            
                            # Enhance frame and detect faces
                            enhanced_frame = enhance_image_quality(frame)
                            rgb = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
                            faces = detect_faces_multi_model(rgb)
                            
                            # If no faces in enhanced, try original
                            if not faces:
                                rgb_orig = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                faces = detect_faces_multi_model(rgb_orig)
                            
                            for top, right, bottom, left in faces:
                                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                                cv2.putText(frame, "Face Detected!", (left, top-10), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            
                            if not faces:
                                cv2.putText(frame, "Face will be detected automatically", (50, 50), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
                            
                            cv2.imshow(window_title, frame)
                            
                            key = cv2.waitKey(1) & 0xFF
                            if key == ord('c'):
                                msg, success = save_face_encoding(user_id, frame)
                                break
                            elif key == ord('q'):
                                msg = 'Face capture cancelled'
                                break
                        
                        cap.release()
                        cv2.destroyAllWindows()

            except Exception as e:
                msg = f"Error during capture: {e}"

        elif action == 'capture_upload':
            user_id = request.form.get('id')
            name = request.form.get('name', '')
            email = request.form.get('email', '')
            form_data = {'id': user_id, 'name': name, 'email': email}
            
            if not user_id:
                msg = "User ID is required for face capture"
                return render_template('index.html', msg=msg, form_data=form_data)
            
            if 'file' not in request.files:
                msg = "No file selected"
                return render_template('index.html', msg=msg, form_data=form_data)
            
            file = request.files['file']
            if file.filename == '':
                msg = "No file selected"
                return render_template('index.html', msg=msg, form_data=form_data)
            
            if file and allowed_file(file.filename):
                try:
                    cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))
                    user = cursor.fetchone()
                    if not user:
                        msg = "User ID not found. Please add user first."
                    else:
                        filename = secure_filename(file.filename)
                        timestamp = str(int(time.time()))
                        filename = f"{timestamp}_{filename}"
                        filepath = os.path.join(upload_dir, filename)
                        file.save(filepath)
                        
                        msg, success = save_face_encoding(user_id, filepath, is_file=True)
                        
                        # Clean up uploaded file
                        if os.path.exists(filepath):
                            os.remove(filepath)
                            
                except Exception as e:
                    msg = f"Error processing uploaded file: {e}"
            else:
                msg = "Invalid file format. Please upload PNG, JPG, JPEG, GIF, or BMP files only."

        elif action == 'update_face_camera':
            update_id = request.form.get('update_id')
            
            if not update_id:
                msg = "Please enter a User ID to update"
            else:
                try:
                    cursor.execute("SELECT * FROM users WHERE id = %s", (update_id,))
                    user = cursor.fetchone()
                    if not user:
                        msg = "User ID not found. Please check the ID and try again."
                    else:
                        cap = cv2.VideoCapture(0)
                        if not cap.isOpened():
                            msg = "Error: Could not access camera"
                        else:
                            window_title = create_animated_window('Update Face Image - Press "c" to capture, "q" to cancel', 800, 600)
                            
                            # Animation effect
                            for alpha in range(0, 100, 5):
                                ret, frame = cap.read()
                                if ret:
                                    overlay = frame.copy()
                                    cv2.rectangle(overlay, (50, 50), (frame.shape[1]-50, 150), (255, 165, 0), -1)
                                    cv2.addWeighted(frame, 0.7, overlay, 0.3, 0, frame)
                                    
                                    cv2.putText(frame, "Updating face image...", (60, 80), 
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                                    cv2.putText(frame, "Press 'C' to capture, 'Q' to cancel", (60, 110), 
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                                    
                                    cv2.imshow(window_title, frame)
                                    cv2.waitKey(50)
                            
                            while True:
                                ret, frame = cap.read()
                                if not ret:
                                    msg = 'Failed to grab frame from camera'
                                    break
                                
                                # Enhanced face detection
                                enhanced_frame = enhance_image_quality(frame)
                                rgb = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
                                faces = detect_faces_multi_model(rgb)
                                
                                # If no faces in enhanced, try original
                                if not faces:
                                    rgb_orig = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                    faces = detect_faces_multi_model(rgb_orig)
                                
                                for top, right, bottom, left in faces:
                                    cv2.rectangle(frame, (left, top), (right, bottom), (255, 165, 0), 2)
                                    cv2.putText(frame, "Face Detected!", (left, top-10), 
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
                                
                                if not faces:
                                    cv2.putText(frame, "Face will be detected automatically", (50, 50), 
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
                                
                                cv2.imshow(window_title, frame)

                                key = cv2.waitKey(1) & 0xFF
                                if key == ord('c'):
                                    msg, success = update_face_encoding(update_id, frame)
                                    break
                                elif key == ord('q'):
                                    msg = 'Face update cancelled'
                                    break
                            cap.release()
                            cv2.destroyAllWindows()

                except Exception as e:
                    msg = f"Error during face update: {e}"

        elif action == 'update_face_upload':
            update_id = request.form.get('update_id')
            
            if not update_id:
                msg = "Please enter a User ID to update"
            elif 'file' not in request.files:
                msg = "No file selected"
            else:
                file = request.files['file']
                if file.filename == '':
                    msg = "No file selected"
                elif file and allowed_file(file.filename):
                    try:
                        cursor.execute("SELECT * FROM users WHERE id = %s", (update_id,))
                        user = cursor.fetchone()
                        if not user:
                            msg = "User ID not found. Please check the ID and try again."
                        else:
                            filename = secure_filename(file.filename)
                            timestamp = str(int(time.time()))
                            filename = f"{timestamp}_{filename}"
                            filepath = os.path.join(upload_dir, filename)
                            file.save(filepath)
                            
                            msg, success = update_face_encoding(update_id, filepath, is_file=True)
                            
                            # Clean up uploaded file
                            if os.path.exists(filepath):
                                os.remove(filepath)
                                
                    except Exception as e:
                        msg = f"Error processing uploaded file: {e}"
                else:
                    msg = "Invalid file format. Please upload PNG, JPG, JPEG, GIF, or BMP files only."

    return render_template('index.html', msg=msg, form_data=form_data)


@app.route('/search', methods=['POST'])
def search():
    msg = ''
    data = {'id': 'not found', 'name': 'not found', 'email': 'not found'}
    image_path = None
    
    cursor = mysql.connection.cursor()
    action = request.form.get('action1')
    
    if action == 'capture_camera':
        cap = None
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                msg = "Error: Could not access camera"
            else:
                window_title = create_animated_window('Face Search - Press "c" to start liveness check, "q" to cancel', 800, 600)
                
                # Animation effect
                for alpha in range(0, 100, 5):
                    ret, img = cap.read()
                    if ret:
                        overlay = img.copy()
                        cv2.rectangle(overlay, (50, 50), (img.shape[1]-50, 150), (0, 255, 255), -1)
                        cv2.addWeighted(img, 0.7, overlay, 0.3, 0, img)
                        
                        cv2.putText(img, "Searching for face match...", (60, 80), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                        cv2.putText(img, "Press 'C' to start, 'Q' to cancel", (60, 110), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                        
                        cv2.imshow(window_title, img)
                        cv2.waitKey(50)
                
                while True:
                    ret, img = cap.read()
                    if not ret:
                        msg = 'Failed to grab frame from camera'
                        break
                    
                    # Enhanced face detection
                    enhanced_img = enhance_image_quality(img)
                    rgb = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB)
                    faces = detect_faces_multi_model(rgb)
                    
                    # If no faces in enhanced, try original
                    if not faces:
                        rgb_orig = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        faces = detect_faces_multi_model(rgb_orig)
                    
                    for top, right, bottom, left in faces:
                        cv2.rectangle(img, (left, top), (right, bottom), (0, 255, 255), 2)
                        cv2.putText(img, "Face Detected!", (left, top-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    if not faces:
                        cv2.putText(img, "Face will be detected automatically", (50, 50), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    cv2.imshow(window_title, img)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('c'):
                        # Perform liveness check
                        liveness_passed, liveness_msg, captured_frame = perform_liveness_check(cap, window_title)
                        
                        if liveness_passed and captured_frame is not None:
                            # Search for face in database
                            search_msg, success, user_data = search_face_encoding(captured_frame)
                            if success:
                                data = {'id': user_data[0], 'name': user_data[1], 'email': user_data[2]}
                                image_path = url_for('static', filename=f'faces/user_{user_data[0]}.jpg')
                                msg = f"Face match found! {search_msg}"
                            else:
                                msg = f"No face match found. {search_msg}"
                        else:
                            msg = liveness_msg
                        break
                    elif key == ord('q'):
                        msg = 'Face search cancelled'
                        break
                        
                cap.release()
                cv2.destroyAllWindows()
                
        except Exception as e:
            msg = f"Error during face search: {e}"

    elif action == 'capture_upload':
        if 'file' not in request.files:
            msg = "No file selected"
        else:
            file = request.files['file']
            if file.filename == '':
                msg = "No file selected"
            elif file and allowed_file(file.filename):
                try:
                    filename = secure_filename(file.filename)
                    timestamp = str(int(time.time()))
                    filename = f"{timestamp}_{filename}"
                    filepath = os.path.join(upload_dir, filename)
                    file.save(filepath)
                    
                    msg, success, user_data = search_face_encoding(filepath, is_file=True)
                    if success:
                        data = {'id': user_data[0], 'name': user_data[1], 'email': user_data[2]}
                        image_path = url_for('static', filename=f'faces/user_{user_data[0]}.jpg')
                    
                    # Clean up uploaded file
                    if os.path.exists(filepath):
                        os.remove(filepath)
                        
                except Exception as e:
                    msg = f"Error processing uploaded file: {e}"
            else:
                msg = "Invalid file format. Please upload PNG, JPG, JPEG, GIF, or BMP files only."
            
    return render_template('search.html', msg=msg, data=data, image_path=image_path)


if __name__ == '__main__':
    app.run()