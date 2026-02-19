import os
import cv2
import numpy as np
from tkinter import Tk, Label, Button, filedialog, Canvas, NW, ttk
from threading import Thread
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageTk

# --- Configuration ---
REAL_DIR = "SOCOFing/Real"  # Path to dataset
MAX_IMAGES = 1000
MATCH_THRESHOLD = 0.1  # Lowe's ratio threshold for feature matching


class FingerprintApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fingerprint Scanner (Pro Edition)")
        self.root.geometry("1200x800")
        self.root.configure(bg='black')

        # --- Upload button ---
        self.upload_btn = Button(root, text="Upload Fingerprint", bg="teal", fg="white",
                                 font=("Arial", 16), command=self.upload_sample)
        self.upload_btn.pack(pady=10)

        # --- Status label ---
        self.status_label = Label(root, text="=====Select a fingerprint to start scanning====",
                                  font=("Arial", 14), fg="white", bg="red")
        self.status_label.pack()

        # --- Progress bar ---
        self.progress = ttk.Progressbar(root, orient="horizontal", length=1000, mode="determinate")
        self.progress.pack(pady=5)

        # --- Progress percentage label ---
        self.percent_label = Label(root, text="Progress: 0%", font=("Arial", 12), fg="cyan", bg="black")
        self.percent_label.pack()

        # --- Canvas for match visualization ---
        self.canvas = Canvas(root, width=1000, height=600, bg="teal")
        self.canvas.pack(pady=10)
        self.img_on_canvas = None

        # Initialize SIFT
        self.sift = cv2.SIFT_create()
        self.sample_path = None

    # --- Step 1: Upload fingerprint sample ---
    def upload_sample(self):
        file_path = filedialog.askopenfilename(
            title="Select Fingerprint Image To Scan",
            filetypes=[("Image Files", "*.bmp *.BMP *.png *.PNG *.jpg *.JPG")]
        )
        if file_path:
            self.sample_path = file_path
            self.status_label.config(text=f"Selected: {os.path.basename(file_path)}")
            Thread(target=self.scan_dataset, daemon=True).start()

    # --- Step 2: Scan dataset for matches ---
    def scan_dataset(self):
        sample = cv2.imread(self.sample_path)
        if sample is None:
            self.update_status("Failed to load the fingerprint image.")
            return

        kp1, des1 = self.sift.detectAndCompute(sample, None)
        if des1 is None:
            self.update_status("No fingerprint features detected in the sample.")
            return

        best_score = 0
        best_image = None
        best_filename = None
        best_matches = None
        kp2_best = None

        files = [f for f in os.listdir(REAL_DIR) if f.lower().endswith(('.bmp', '.png', '.jpg'))][:MAX_IMAGES]
        total_files = len(files)

        def process_image(file, index):
            nonlocal best_score, best_image, best_filename, best_matches, kp2_best
            img_path = os.path.join(REAL_DIR, file)
            img = cv2.imread(img_path)
            if img is None:
                return

            kp2, des2 = self.sift.detectAndCompute(img, None)
            if des2 is None:
                return

            matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 10}, {})
            matches = matcher.knnMatch(des1, des2, k=2)
            good_matches = [m for m, n in matches if m.distance < MATCH_THRESHOLD * n.distance]

            if len(kp1) == 0 or len(kp2) == 0:
                return

            score = len(good_matches) / min(len(kp1), len(kp2)) * 100

            if score > best_score:
                best_score = score
                best_image = img
                best_filename = file
                best_matches = good_matches
                kp2_best = kp2

            self.root.after(0, lambda: self.update_progress(index + 1, total_files, file))

        with ThreadPoolExecutor(max_workers=8) as executor:
            for idx, f in enumerate(files):
                executor.submit(process_image, f, idx)

        # After processing
        if best_image is not None:
            self.display_result(sample, kp1, best_image, kp2_best, best_matches, best_filename, best_score)
            self.print_biometric_comments(best_score)
        else:
            self.update_status("No good match found.")

    # --- Update GUI elements during scan ---
    def update_status(self, text):
        self.status_label.config(text=text)

    def update_progress(self, current, total, filename):
        percentage = (current / total) * 100
        self.progress['value'] = percentage
        self.percent_label.config(text=f"Progress: {percentage:.1f}% ({current}/{total})")
        self.status_label.config(text=f"Scanning: {filename}")
        self.root.update_idletasks()

    # --- Step 3: Display results on the canvas ---
    def display_result(self, sample, kp1, best_image, kp2, matches, filename, score):
        self.update_status(f"BEST MATCH: {filename} | SCORE: {score:.2f}%")

        result = cv2.drawMatches(sample, kp1, best_image, kp2, matches, None)
        canvas_w, canvas_h = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale_w = canvas_w / result.shape[1]
        scale_h = canvas_h / result.shape[0]
        scale = min(scale_w, scale_h)
        result = cv2.resize(result, (int(result.shape[1] * scale), int(result.shape[0] * scale)))

        img_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
        self.canvas.imgtk = imgtk
        self.canvas.create_image(0, 0, anchor=NW, image=imgtk)

    # --- Step 4: Print biometric matching comments ---
    def print_biometric_comments(self, score):
        print("\n--- Biometric Matching Comments ---")
        print("1. SIFT keypoints identify unique fingerprint minutiae patterns.")
        print("2. FLANN efficiently matches feature descriptors between images.")
        print("3. Lowe’s ratio test removes weak or false matches for reliability.")
        print("4. A high score indicates strong similarity in minutiae structure.")
        print(f"5. Current best match score: {score:.2f}%")
        if score > 70:
            print("Strong Match: Likely the same person.")
        elif score > 50:
            print("Moderate Match: Possible match, needs further verification.")
        else:
            print("Weak Match: Likely not the same fingerprint.")
        print("--- End of Biometric Analysis ---\n")


# --- Run App ---
if __name__ == "__main__":
    root = Tk()
    app = FingerprintApp(root)
    root.mainloop()
