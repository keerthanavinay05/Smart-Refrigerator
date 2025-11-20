from ultralytics import YOLO
import cv2
import numpy as np
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import tkinter as tk
from tkinter import filedialog, messagebox, Label, Button
from PIL import Image, ImageTk
import os
from collections import Counter

# Email Configuration
SMTP_SERVER = "smtp.gmail.com"  # Replace with your SMTP server
SMTP_PORT = 587  # Usually 587 for TLS
EMAIL_SENDER = "keerthanav2605@gmail.com"  # Replace with sender email
EMAIL_PASSWORD = "elhr paka yeai ortq" #"hgvs ptex spzq sxvu"#"sxmz boic fukb dxyw"  # Replace with your email password
EMAIL_RECEIVER = "keerthanajayanna26@gmail.com"  # Replace with recipient email just email me this code to this "br.reddy231@gmail" i will send you the updated one okk
def send_email(fruit_counts):
    """Send an email notification if detected fruits and vegetables are less than 3."""
    subject = "Low Fruit/Vegetable Detection Alert"
    body = f"Warning: Only {sum(fruit_counts.values())} fruits/vegetables detected!\nDetails: {fruit_counts}"
    
    msg = MIMEMultipart()
    msg["From"] = EMAIL_SENDER
    msg["To"] = EMAIL_RECEIVER
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))
    
    #try:
    server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
    server.starttls()
    server.login(EMAIL_SENDER, EMAIL_PASSWORD)
    server.sendmail(EMAIL_SENDER, EMAIL_RECEIVER, msg.as_string())
    server.quit()
    print("✅ Email notification sent successfully.")
    messagebox.showinfo("Email Sent", f"Notification sent to {EMAIL_RECEIVER}")
    #except Exception as e:
        #print(f"❌ Failed to send email: {e}")
        #messagebox.showerror("Email Error", f"Failed to send email: {e}")

def load_model(model_path):
    """Load the trained YOLOv8 model."""
    if not os.path.exists(model_path):
        messagebox.showerror("Error", f"Model file not found: {model_path}")
        return None
    return YOLO(model_path)

def run_inference(model, source, image_label):
    """Run YOLOv8 inference on the given source and count detected fruits and vegetables."""
    if not os.path.exists(source):
        messagebox.showerror("Error", f"Image file not found: {source}")
        return
    
    results = model(source)  # Run prediction

    object_counts = Counter()
    for result in results:
        for box in result.boxes:
            cls = int(box.cls.item())  # Get class index correctly
            class_name = model.names.get(cls, "Unknown")  # Get class name safely
            object_counts[class_name] += 1
    
    # Define fruit and vegetable categories (update based on your model's labels)
    fruit_veg_categories = {"apple", "banana", "orange", "grape", "mango", "strawberry", "carrot", "tomato", "potato"}
    fruit_counts = {k: v for k, v in object_counts.items() if k in fruit_veg_categories}
    
    # Print detected items and their count
    total_fruits = sum(fruit_counts.values())
    print("Detected Fruits/Vegetables:")
    for item, count in fruit_counts.items():
        print(f"{item}: {count}")
    print(f"Total Fruits/Vegetables Detected: {total_fruits}")
    
    # Send an email if detected count is less than the threshold (3)
    if total_fruits < 3:
        send_email(fruit_counts)

    # Display the detected image with bounding boxes
    result_image = results[0].plot()  # Get annotated image
    cv2.imwrite("detected.jpg", result_image)  # Save for display
    detected_image = Image.open("detected.jpg")
    detected_image = detected_image.resize((300, 300))
    photo = ImageTk.PhotoImage(detected_image)
    image_label.config(image=photo)
    image_label.image = photo  # Keep a reference to avoid garbage collection

def select_image(image_label):
    """Open a file dialog to select an image and run inference."""
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if file_path:
        print(f"Selected file: {file_path}")  # Debugging
        model = load_model("best.pt")  # Change to your actual model path
        if model:
            run_inference(model, file_path, image_label)

def main():
    """Create a simple GUI for selecting an image and displaying detection results."""
    root = tk.Tk()
    root.title("YOLOv8 Object Detection")
    root.geometry("500x600")
    
    label = Label(root, text="Select an image for detection", font=("Arial", 12))
    label.pack(pady=10)
    
    btn = Button(root, text="Choose Image", font=("Arial", 12), command=lambda: select_image(image_label))
    btn.pack(pady=10)
    
    image_label = Label(root)
    image_label.pack(pady=10)
    
    root.mainloop()

if __name__ == "__main__":
    main()

