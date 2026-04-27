import json
import os
import sys
import random
import base64
import pathlib
import platform
import pickle

import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as tf_image
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess

from django.shortcuts import render, redirect
from django.http import StreamingHttpResponse, JsonResponse
from django.contrib import messages
from django.core.files.base import ContentFile
from django.conf import settings

from .forms import UserRegistrationForm
from .models import UserRegistrationModel, AcnePredictionModel


# ──────────────────────────────────────────
# DISEASE INFO DICTIONARY
# ──────────────────────────────────────────

DISEASE_INFO = {
    'Blackheads': {
        'description': 'Blackheads are open comedones filled with excess oil and dead skin. The dark color is caused by the oxidation of surface pigment (melanin) when exposed to air.',
        'cure': 'Regular exfoliation with Salicylic Acid or using topical Retinoids.',
        'precautions': 'Avoid squeezing, use non-comedogenic makeup, and maintain a consistent double-cleansing routine.',
        'severity': 'Mild',
        'icon': 'fa-circle-dot'
    },
    'Whiteheads': {
        'description': 'Whiteheads are closed comedones. They form when hair follicles become clogged with oil and dead skin cells, but the pore remains closed, preventing oxidation.',
        'cure': 'Benzoyl peroxide, Salicylic acid, or over-the-counter retinoid gels.',
        'precautions': 'Wash your face twice daily with a gentle cleanser and avoid touching your face frequently.',
        'severity': 'Mild',
        'icon': 'fa-circle'
    },
    'Papules': {
        'description': 'Papules are small, red, tender bumps on the skin. They are a type of inflammatory acne and occur when hair follicle walls break under pressure.',
        'cure': 'Topical antibiotics or benzoyl peroxide treatments recommended by a dermatologist.',
        'precautions': 'Avoid abrasive scrubs and picking at the bumps, which can lead to scarring.',
        'severity': 'Moderate',
        'icon': 'fa-bahai'
    },
    'Pustules': {
        'description': 'Pustules are inflamed, red circles with white or yellow centers filled with pus. They are common in hormonal acne.',
        'cure': 'Topical or oral antibiotics. In some cases, professional extraction is needed.',
        'precautions': 'Never pop pustules as it spreads bacteria and increases inflammation.',
        'severity': 'Moderate',
        'icon': 'fa-burst'
    },
    'Cyst': {
        'description': 'Cystic acne is the most severe form, consisting of large, painful, pus-filled lumps deep under the skin. They often lead to permanent scarring.',
        'cure': 'Requires professional medical treatment, usually Isotretinoin or prescription-strength oral antibiotics.',
        'precautions': 'Consult a dermatologist immediately. Avoid high-glycemic foods and dairy which may trigger flare-ups.',
        'severity': 'Severe',
        'icon': 'fa-triangle-exclamation'
    }
}


# ──────────────────────────────────────────
# VGG16 MODEL — LAZY LOADER
# ──────────────────────────────────────────

ACNE_MODEL = None

def get_model():
    global ACNE_MODEL
    if ACNE_MODEL is None:
        model_path = os.path.join(settings.MEDIA_ROOT, 'models', 'VGG16_dcgan_best.keras')
        if os.path.exists(model_path):
            try:
                ACNE_MODEL = load_model(model_path)
                print("--- AI Model Loaded Successfully ---")
            except Exception as e:
                print(f"--- Error Loading Model: {e} ---")
        else:
            print(f"--- Model file not found at {model_path} ---")
    return ACNE_MODEL


# ──────────────────────────────────────────
# YOLO MODEL — LAZY LOADER
# ──────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLO_PATH = os.path.join(BASE_DIR, 'yolov5')
MODEL_PATH = os.path.join(BASE_DIR, 'media/models/acne_yolo.pt')

if YOLO_PATH not in sys.path:
    sys.path.insert(0, YOLO_PATH)

YOLO_MODEL = None

def get_yolo_model():
    global YOLO_MODEL
    if YOLO_MODEL is None:
        # Fix for Windows: PosixPath → WindowsPath
        if platform.system() == "Windows":
            pathlib.PosixPath = pathlib.WindowsPath

        YOLO_MODEL = torch.hub.load(
            'ultralytics/yolov5',
            'custom',
            path=MODEL_PATH,
            force_reload=False,
            trust_repo=True
        )
        YOLO_MODEL.conf = 0.05  # default — matches standalone script exactly
        print("--- YOLO Model Loaded Successfully ---")
    return YOLO_MODEL


def run_yolo(img, conf=0.05):
    """
    Thread-safe YOLO inference.
    Sets conf immediately before inference and restores immediately after,
    so gen_frames at 0.25 never bleeds into upload/capture calls.
    """
    model = get_yolo_model()
    model.conf = conf
    results = model(img)
    model.conf = 0.05  # always restore to default
    return results


# ──────────────────────────────────────────
# REJECTION MODEL CLASSES
# ──────────────────────────────────────────

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.features = nn.Sequential(*list(base.children())[:-1])

    def forward(self, x):
        with torch.no_grad():
            feat = self.features(x)
            feat = feat.squeeze(-1).squeeze(-1)
        return feat


class RejectionModel:
    """
    Gate 1 — IsolationForest  : general anomaly detection
    Gate 2 — Mahalanobis dist : distance from training cluster center
    BOTH must pass → ACCEPT. Either fails → REJECT.
    """
    def __init__(self, contamination=0.05, pca_components=128, mahal_threshold_percentile=99):
        self.contamination = contamination
        self.pca_components = pca_components
        self.mahal_threshold_percentile = mahal_threshold_percentile
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=pca_components, random_state=42)
        self.iso_forest = IsolationForest(
            n_estimators=200, contamination=contamination,
            random_state=42, n_jobs=-1)
        self.mean = None
        self.cov_inv = None
        self.mahal_threshold = None
        self.is_trained = False

    def _mahal_distances(self, feats_pca):
        diff = feats_pca - self.mean
        left = diff @ self.cov_inv
        return np.sqrt(np.einsum('ij,ij->i', left, diff))

    def predict(self, features):
        assert self.is_trained, 'Train the model first!'
        feats_scaled = self.scaler.transform(features)
        feats_pca = self.pca.transform(feats_scaled)
        iso_preds = self.iso_forest.predict(feats_pca)
        iso_scores = self.iso_forest.score_samples(feats_pca)
        mahal_dists = self._mahal_distances(feats_pca)
        decisions, details = [], []
        for i in range(len(features)):
            iso_ok = (iso_preds[i] == 1)
            mahal_ok = (mahal_dists[i] <= self.mahal_threshold)
            accepted = iso_ok and mahal_ok
            decisions.append('ACCEPT' if accepted else 'REJECT')
            details.append({
                'iso_score': round(float(iso_scores[i]), 4),
                'iso_gate': 'PASS' if iso_ok else 'FAIL',
                'mahal_distance': round(float(mahal_dists[i]), 2),
                'mahal_gate': 'PASS' if mahal_ok else 'FAIL',
                'decision': 'ACCEPT' if accepted else 'REJECT'
            })
        return decisions, details

    @staticmethod
    def load(path='rejection_model.pkl'):
        with open(path, 'rb') as f:
            m = pickle.load(f)
        return m


# ──────────────────────────────────────────
# REJECTION MODEL — LAZY LOADERS
# ──────────────────────────────────────────

REJECTION_MODEL = None
FEATURE_EXTRACTOR = None


def get_rejection_model():
    global REJECTION_MODEL
    if REJECTION_MODEL is None:
        # Fix for pickle: ensure classes are available as they were when pickled in Jupyter
        sys.modules['__main__'].RejectionModel = RejectionModel
        sys.modules['__main__'].FeatureExtractor = FeatureExtractor

        model_path = os.path.join(settings.MEDIA_ROOT, 'models', 'rejection_model.pkl')
        REJECTION_MODEL = RejectionModel.load(model_path)

        # Balanced rejection strictness (0.5 = middle-ground)
        REJECTION_STRICTNESS = 0.5
        if hasattr(REJECTION_MODEL, 'mahal_threshold'):
            REJECTION_MODEL.mahal_threshold *= REJECTION_STRICTNESS

        print(f"--- Rejection Model Loaded (Strictness: {REJECTION_STRICTNESS}) ---")
    return REJECTION_MODEL


def get_feature_extractor():
    global FEATURE_EXTRACTOR
    if FEATURE_EXTRACTOR is None:
        FEATURE_EXTRACTOR = FeatureExtractor().to(DEVICE)
        FEATURE_EXTRACTOR.eval()
    return FEATURE_EXTRACTOR


# ──────────────────────────────────────────
# IMAGE VALIDATION HELPERS
# ──────────────────────────────────────────

def detect_blur(image_path, threshold=20.0):
    """Detects if an image is blurry using the Variance of Laplacian method."""
    try:
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            img = cv2.imread(image_path)
        if img is None:
            return False, 0  # Safe fallback

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        return variance < threshold, variance
    except Exception as e:
        print(f"Blur detection error: {e}")
        return False, 0


def is_skin_image(image_path, min_skin_percent=15.0):
    """
    Heuristic check: does the image contain enough skin-like colors?
    Filters out screenshots/UI images which have very little skin tone.
    """
    try:
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return True  # Fallback to ML model

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([25, 170, 255], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_pixels = cv2.countNonZero(mask)
        total_pixels = img.shape[0] * img.shape[1]
        skin_percent = (skin_pixels / total_pixels) * 100

        print(f"Skin Heuristic Check: {skin_percent:.2f}% (Threshold: {min_skin_percent}%)")
        return skin_percent >= min_skin_percent
    except Exception as e:
        print(f"Skin heuristic error: {e}")
        return True  # Fallback to ML model


def rejection_check(image_path):
    """Checks if the image belongs to the skin/acne domain using a hybrid approach."""

    # Gate 1: Heuristic color filter
    if not is_skin_image(image_path):
        return True, {'decision': 'REJECT', 'reason': 'Low skin tone detected (likely a screenshot)'}

    # Gate 2: ML model domain check
    extractor = get_feature_extractor()
    model = get_rejection_model()

    img = Image.open(image_path).convert('RGB')
    tensor = IMAGE_TRANSFORM(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        features = extractor(tensor).cpu().numpy()

    decisions, details = model.predict(features)
    print(
        f"ML Rejection Check: {decisions[0]} | "
        f"ISO: {details[0]['iso_score']} | "
        f"Mahal: {details[0]['mahal_distance']} "
        f"(Threshold: {model.mahal_threshold})"
    )
    return decisions[0] == 'REJECT', details[0]


# ──────────────────────────────────────────
# AUTH VIEWS
# ──────────────────────────────────────────

def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, 'Registration Successful! Your account is pending activation.')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            for field, errors in form.errors.items():
                for error in errors:
                    messages.error(request, f"{error}")
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print(f"Login ID = {loginid}")
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            if check.status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.error(request, 'Your account is not activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print(f'Exception: {str(e)}')
        messages.error(request, 'Invalid Login ID or Password')
    return render(request, 'UserLogin.html', {})


# ──────────────────────────────────────────
# GENERAL PAGES
# ──────────────────────────────────────────

def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})


def eda(request):
    json_path = os.path.join(settings.MEDIA_ROOT, 'json', 'eda_distribution.json')
    table_data = []
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            eda_data = json.load(f)
            classes = eda_data.get('train', {}).keys()
            for cls in classes:
                tr = eda_data.get('train', {}).get(cls, 0)
                vl = eda_data.get('valid', {}).get(cls, 0)
                ts = eda_data.get('test', {}).get(cls, 0)
                table_data.append({
                    'class': cls,
                    'train': tr,
                    'valid': vl,
                    'test': ts,
                    'total': tr + vl + ts
                })
    return render(request, 'users/eda.html', {'eda_table': table_data})


def training(request):
    json_path = os.path.join(settings.MEDIA_ROOT, 'json', 'summary.json')
    summary_data = {}
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            summary_data = json.load(f)

    context = {
        'summary': summary_data,
        'model_list': ['VGG16', 'ResNet50'],
        'type_list': ['baseline', 'dcgan'],
        'gan_samples': ['Pustules', 'Whiteheads']
    }
    return render(request, 'users/training.html', context)


# ──────────────────────────────────────────
# MAIN PREDICTION (VGG16)
# ──────────────────────────────────────────

def prediction(request):
    if request.method == 'POST':
        user_id = request.session.get('id')
        if not user_id:
            return redirect('UserLogin')

        uploaded_image = request.FILES.get('acne_image')
        if not uploaded_image:
            messages.error(request, 'Please upload an image.')
            return redirect('prediction')

        # Save image temporarily for pre-processing checks
        pred_dir = os.path.join(settings.MEDIA_ROOT, 'prediction_images')
        os.makedirs(pred_dir, exist_ok=True)
        temp_image_path = os.path.join(pred_dir, uploaded_image.name)

        with open(temp_image_path, 'wb+') as destination:
            for chunk in uploaded_image.chunks():
                destination.write(chunk)

        # Step 1: Blur Detection
        is_blur, blur_score = detect_blur(temp_image_path)
        if is_blur:
            return render(request, 'users/predictForm.html', {
                'is_blur': True,
                'blur_score': round(blur_score, 2),
                'temp_image_url': f"{settings.MEDIA_URL}prediction_images/{uploaded_image.name}"
            })

        # Step 2: Rejection Model (Domain Validation)
        try:
            is_rejected, rejection_details = rejection_check(temp_image_path)
            if is_rejected:
                return render(request, 'users/predictForm.html', {
                    'is_invalid': True,
                    'rejection_details': rejection_details,
                    'temp_image_url': f"{settings.MEDIA_URL}prediction_images/{uploaded_image.name}"
                })
        except Exception as e:
            print(f"Rejection model error: {e}")
            # Continue to prediction even if rejection model fails

        # Step 3: Main Model Prediction
        try:
            user = UserRegistrationModel.objects.get(id=user_id)
            prediction_record = AcnePredictionModel.objects.create(
                user=user,
                image=uploaded_image,
                result='Processing...'
            )

            model = get_model()
            if model:
                img_path = prediction_record.image.path

                img = tf_image.load_img(img_path, target_size=(224, 224))
                x = tf_image.img_to_array(img)
                x = np.expand_dims(x, axis=0)
                x = vgg_preprocess(x)

                preds = model.predict(x)
                class_idx = np.argmax(preds[0])

                # Alphabetical order — matches flow_from_directory during training
                classes = ['Blackheads', 'Cyst', 'Papules', 'Pustules', 'Whiteheads']
                predicted_result = classes[class_idx]

                prediction_record.result = predicted_result
                prediction_record.model_name = 'resnet-degan'
                prediction_record.save()

                info = DISEASE_INFO.get(predicted_result, {})

                return render(request, 'users/predictForm.html', {
                    'result': predicted_result,
                    'prediction': prediction_record,
                    'info': info
                })
            else:
                return render(request, 'users/predictForm.html', {'result': 'Model unavailable'})

        except Exception as e:
            print(f"Prediction Error: {e}")
            messages.error(request, f'Error during prediction: {str(e)}')
            return render(request, 'users/predictForm.html')

    return render(request, 'users/predictForm.html')

# ──────────────────────────────────────────
# HISTORY & DELETE
# ──────────────────────────────────────────
def UserHistory(request):
    user_id = request.session.get('id')
    if user_id:
        user = UserRegistrationModel.objects.get(id=user_id)
        history = AcnePredictionModel.objects.filter(user=user).order_by('-timestamp')
        return render(request, 'users/history.html', {'records': history})
    return redirect('UserLogin')

def DeletePrediction(request, id):
    user_id = request.session.get('id')
    if not user_id:
        return redirect('UserLogin')

    try:
        record = AcnePredictionModel.objects.get(id=id, user_id=user_id)
        record.delete()
        messages.success(request, 'Prediction record deleted successfully.')
    except AcnePredictionModel.DoesNotExist:
        messages.error(request, 'Record not found.')

    return redirect('UserHistory')
# ──────────────────────────────────────────
# LIVE DETECTION — STREAMING
# ──────────────────────────────────────────
def gen_frames():
    """
    Streams YOLO-annotated webcam frames as MJPEG.
    Uses run_yolo(conf=0.25) so the global conf is never permanently mutated.
    """
    camera = cv2.VideoCapture(0)
    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
            frame = cv2.resize(frame, (832, 832))
            try:
                results = run_yolo(frame, conf=0.25)  # live stream — higher conf, less noise
                results.render()
                frame = results.ims[0].copy()
                detections = results.pandas().xyxy[0]
                count = len(detections)
                cv2.putText(frame, f"Detections: {count}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            except Exception as e:
                print(f"YOLO Error: {e}")
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    finally:
        camera.release()

def live_detection(request):
    """Render the live detection page."""
    return render(request, 'users/live_detection.html')

def video_feed(request):
    """Stream the MJPEG video feed."""
    return StreamingHttpResponse(
        gen_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )

def check_camera(request):
    """
    Checks if the camera hardware is available and functional 
    without keeping the stream open in the background.
    """
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        return JsonResponse({'status': 'error', 'message': 'Camera hardware not detected'})
    
    success, frame = camera.read()
    camera.release()  # CRITICAL: Release immediately after check
    
    if success:
        return JsonResponse({'status': 'success', 'message': 'Camera is ready'})
    else:
        return JsonResponse({'status': 'error', 'message': 'Camera detected but failed to capture frame'})

# ──────────────────────────────────────────
# YOLO DETECTION HELPERS
# ──────────────────────────────────────────

def process_detections(detections):
    """
    Filters detections by confidence and returns (result, count, summary).
    Threshold matches model.conf = 0.05 exactly.
    """
    if not detections.empty:
        filtered = detections[detections['confidence'] > 0.05]
        if not filtered.empty:
            top = filtered.sort_values(by='confidence', ascending=False).iloc[0]
            result = top['name']
            count = len(filtered)
            labels = filtered['name'].value_counts().to_dict()
            summary = ", ".join([f"{k}({v})" for k, v in labels.items()])
        else:
            result = "Low Confidence"
            count = 0
            summary = "No strong detections"
    else:
        result = "No Acne Detected"
        count = 0
        summary = "No detections"
    return result, count, summary

def draw_boxes_and_save(img, detections, save_path):
    """
    Draws bounding boxes onto img for each detection row, then saves to save_path.
    Uses cv2.imencode → open().write() to prevent silent failures on Windows paths.
    """
    for _, row in detections.iterrows():
        x1, y1 = int(row['xmin']), int(row['ymin'])
        x2, y2 = int(row['xmax']), int(row['ymax'])
        label = row['name']
        conf  = row['confidence']

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(
            img,
            f"{label} {conf:.2f}",
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 0, 255), 2
        )

    cv2.putText(
        img,
        f"Detections: {len(detections)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (255, 0, 0), 2
    )

    ext = os.path.splitext(save_path)[-1].lower()
    encode_ext = '.png' if ext == '.png' else '.jpg'
    ret, buffer = cv2.imencode(encode_ext, img)
    if not ret:
        print(f"[draw_boxes_and_save] imencode failed for: {save_path}")
        return False

    with open(save_path, 'wb') as f:
        f.write(buffer.tobytes())

    print(f"[draw_boxes_and_save] Annotated image saved → {save_path}")
    return True

# ──────────────────────────────────────────
# CAMERA CAPTURE PREDICTION
# ──────────────────────────────────────────

def capture_prediction(request):
    """
    Receives a base64-encoded webcam capture, runs YOLO at conf=0.05,
    draws boxes, saves annotated image to DB, returns JSON.
    """
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'Invalid request method'})

    try:
        data = json.loads(request.body)
        image_data = data.get('image')

        fmt, imgstr = image_data.split(';base64,')
        ext = fmt.split('/')[-1]

        image_file = ContentFile(
            base64.b64decode(imgstr),
            name=f"capture_{random.randint(1000, 9999)}.{ext}"
        )

        user_id = request.session.get('id')
        user = UserRegistrationModel.objects.get(id=user_id)

        prediction_record = AcnePredictionModel.objects.create(
            user=user,
            image=image_file,
            result='Processing...'
        )

        img = cv2.imdecode(np.fromfile(prediction_record.image.path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            img = cv2.imread(prediction_record.image.path)
        if img is None:
            prediction_record.delete()
            return JsonResponse({'status': 'error', 'message': 'Could not read saved image'})

        img = cv2.resize(img, (832, 832))

        # ← run_yolo ensures conf=0.05 regardless of live stream state
        results = run_yolo(img, conf=0.05)
        detections = results.pandas().xyxy[0]

        print(f"[capture_prediction] Raw detections: {len(detections)}")
        print(detections)

        # Draw boxes and save annotated image
        filtered_detections = detections[detections['confidence'] > 0.05].copy()
        pred_dir = os.path.join(settings.MEDIA_ROOT, 'prediction_images')
        os.makedirs(pred_dir, exist_ok=True)
        output_name = f"boxed_{os.path.basename(prediction_record.image.path)}"
        output_path = os.path.join(pred_dir, output_name)
        draw_boxes_and_save(img, filtered_detections, output_path)

        result, count, summary = process_detections(detections)
        prediction_record.result = f"{result} ({count} spots)" if count > 0 else result
        prediction_record.annotated_image = f"prediction_images/{output_name}"
        prediction_record.model_name = 'yolov5'
        prediction_record.save()

        return JsonResponse({
            'status': 'success',
            'result': result,
            'count': count,
            'summary': summary,
            'annotated_image_url': f"{settings.MEDIA_URL}prediction_images/{output_name}",
            'prediction_id': prediction_record.id
        })

    except Exception as e:
        print(f"Capture Error: {e}")
        import traceback; traceback.print_exc()
        return JsonResponse({'status': 'error', 'message': str(e)})

# ──────────────────────────────────────────
# IMAGE UPLOAD LIVE PREDICTION
# ──────────────────────────────────────────

def upload_live_prediction(request):
    """
    Receives a base64-encoded uploaded image, runs YOLO at conf=0.05,
    draws bounding boxes, saves annotated image to DB, returns JSON.
    """
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'Invalid request method'})

    try:
        data = json.loads(request.body)
        image_data = data.get('image')

        fmt, imgstr = image_data.split(';base64,')
        ext = fmt.split('/')[-1]

        image_file = ContentFile(
            base64.b64decode(imgstr),
            name=f"upload_{random.randint(1000, 9999)}.{ext}"
        )

        user_id = request.session.get('id')
        user = UserRegistrationModel.objects.get(id=user_id)

        prediction_record = AcnePredictionModel.objects.create(
            user=user,
            image=image_file,
            result='Processing...'
        )

        img_path = prediction_record.image.path

        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            img = cv2.imread(img_path)
        if img is None:
            prediction_record.delete()
            return JsonResponse({'status': 'error', 'message': 'Could not read uploaded image'})

        img_resized = cv2.resize(img, (832, 832))

        # ← run_yolo ensures conf=0.05 regardless of live stream state
        results = run_yolo(img_resized, conf=0.05)
        raw_detections = results.pandas().xyxy[0]

        print(f"[upload_live_prediction] Raw detections: {len(raw_detections)}")
        print(raw_detections)

        filtered_detections = raw_detections[raw_detections['confidence'] > 0.05].copy()

        pred_dir = os.path.join(settings.MEDIA_ROOT, 'prediction_images')
        os.makedirs(pred_dir, exist_ok=True)
        output_name = f"boxed_{os.path.basename(img_path)}"
        output_path = os.path.join(pred_dir, output_name)

        saved = draw_boxes_and_save(img_resized, filtered_detections, output_path)
        if not saved:
            cv2.imwrite(output_path, img_resized)

        annotated_url = f"{settings.MEDIA_URL}prediction_images/{output_name}"

        result, count, summary = process_detections(raw_detections)
        prediction_record.result = f"{result} ({count} spots)" if count > 0 else result
        prediction_record.annotated_image = f"prediction_images/{output_name}"
        prediction_record.model_name = 'yolov5'
        prediction_record.save()

        return JsonResponse({
            'status': 'success',
            'result': result,
            'count': count,
            'summary': summary,
            'annotated_image_url': annotated_url,
            'prediction_id': prediction_record.id
        })

    except Exception as e:
        print(f"Upload Error: {e}")
        import traceback; traceback.print_exc()
        return JsonResponse({'status': 'error', 'message': str(e)})