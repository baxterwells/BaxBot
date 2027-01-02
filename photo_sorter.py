import base64
import os
import shutil
import io
import sqlite3
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
from PIL import Image
import subprocess
import time
import pillow_heif
import multiprocessing
import csv  # Added for structured logging
from functools import partial
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

# Register HEIF opener with Pillow
pillow_heif.register_heif_opener()

# --- CONFIGURATION ---
VISUAL_MODEL_NAME = "llava"
JUDGE_MODEL_NAME = "mistral"
SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif")
VIDEO_EXTENSIONS = (".mov", ".mp4", ".mpeg", ".mpg", ".avi", ".mkv", ".wmv", ".flv", ".webm", ".m4v")
GIF_EXTENSIONS = (".gif",)
MAX_WORKERS = 2 

VISUAL_TOKEN_LIMIT = 512
JUDGE_TOKEN_LIMIT = 20

# --- STATE MANAGEMENT ---

class SessionLogger:
    """Handles structured CSV logging for the current session."""
    def __init__(self, csv_path):
        self.csv_path = csv_path
        # Initialize the CSV file with a header
        with open(self.csv_path, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['filename', 'status', 'description', 'best_match'])

    def log_event(self, filename, status, description, best_match):
        """Appends a single row to the CSV."""
        with open(self.csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([filename, status, description, best_match])

class StateTracker:
    """Handles the SQLite database for tracking file progress."""
    def __init__(self, db_path):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS files (
                    path TEXT PRIMARY KEY,
                    filename TEXT,
                    status TEXT,
                    best_match TEXT,
                    description TEXT
                )
            """)
            conn.commit()

    def add_files_from_scan(self, file_list):
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO files (path, filename, status) VALUES (?, ?, ?)",
                [(f, os.path.basename(f), 'PENDING') for f in file_list]
            )
            conn.commit()

    def get_pending_files(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT path FROM files WHERE status = 'PENDING' OR status = 'ERROR'")
            return [row[0] for row in cursor.fetchall()]

    def mark_success(self, path, best_match, description):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE files SET status = 'SUCCESS', best_match = ?, description = ? WHERE path = ?",
                (best_match, description, path)
            )
            conn.commit()

    def mark_error(self, path, description):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE files SET status = 'ERROR', description = ? WHERE path = ?",
                (description, path)
            )
            conn.commit()

    def get_stats(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT status, COUNT(*) FROM files GROUP BY status")
            return dict(cursor.fetchall())

# --- UTILITIES ---

def get_user_inputs():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    
    source_folder = None
    target_folder = None
    target_subjects_input = ""
    db_dir = None
    
    try:
        messagebox.showinfo("Step 1", "Select the folder containing images you want to sort.")
        source_folder = filedialog.askdirectory(title="Select source folder")
        if not source_folder: return None, None, None, None, False, False, False

        messagebox.showinfo("Step 2", "Select the folder where results will be stored.")
        destination_parent = filedialog.askdirectory(title="Select destination folder")
        if not destination_parent: return None, None, None, None, False, False, False

        messagebox.showinfo("Step 3", "Create a new sub-folder?")
        create_new = messagebox.askyesno("Folder Setup", "Do you want to CREATE a new sub-folder?")
        
        if create_new:
            name_input = simpledialog.askstring("New Folder Name", "Enter sub-folder name:", initialvalue="Sorted Photos")
            if not name_input: return None, None, None, None, False, False, False
            target_folder = os.path.join(destination_parent, name_input)
        else:
            target_folder = destination_parent

        messagebox.showinfo("Step 4", "Set file type preferences:")
        copy_videos = messagebox.askyesno("File Types", "Copy VIDEOS?")
        copy_gifs = messagebox.askyesno("FileTypes", "Copy GIFs?")
        copy_unsupported = messagebox.askyesno("File Types", "Copy UNSUPPORTED?")

        messagebox.showinfo("Step 5", "Enter search criteria (e.g., 'dog, car').")
        keywords_input = simpledialog.askstring("Search Criteria", "What are you looking for?", initialvalue="")
        if not keywords_input: return None, None, None, None, False, False, False
        target_subjects_input = keywords_input
            
        messagebox.showinfo("Step 6", "Select Database Directory.")
        db_dir = filedialog.askdirectory(title="Select database folder")
        if not db_dir: return None, None, None, None, False, False, False
            
    finally:
        root.quit()
        root.destroy()
        
    return source_folder, target_folder, target_subjects_input, db_dir, copy_videos, copy_gifs, copy_unsupported

def create_cancel_window():
    cancel_state = {"requested": False}
    root = tk.Tk()
    root.title("Photo Search")
    root.attributes("-topmost", True)
    root.resizable(False, False)
    def request_cancel(event=None): cancel_state["requested"] = True
    tk.Label(root, text="Searching photos...").pack(padx=20, pady=(14, 4))
    tk.Button(root, text="Cancel (Command+X)", command=request_cancel).pack(padx=20, pady=(4, 14))
    root.bind("<Command-x>", request_cancel)
    root.bind("<Control-x>", request_cancel)
    root.protocol("WM_DELETE_WINDOW", request_cancel)
    return root, cancel_state

def encode_image_to_base64(image_path):
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        buffer = io.BytesIO()
        rgb_img.save(buffer, format="JPEG")
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

def scan_folder_contents(folder_path):
    image_paths, video_paths, gif_paths, unsupported_paths = [], [], [], []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.startswith('._'): continue
            full_path = os.path.join(root, file)
            ext = file.lower()
            if any(ext.endswith(e) for e in SUPPORTED_EXTENSIONS): image_paths.append(full_path)
            elif any(ext.endswith(e) for e in VIDEO_EXTENSIONS): video_paths.append(full_path)
            elif any(ext.endswith(e) for e in GIF_EXTENSIONS): gif_paths.append(full_path)
            else: unsupported_paths.append(full_path)
    return image_paths, video_paths, gif_paths, unsupported_paths

def get_unique_destination(directory, filename):
    name, ext = os.path.splitext(filename)
    counter = 1
    target_path = os.path.join(directory, filename)
    while os.path.exists(target_path):
        target_path = os.path.join(directory, f"{name}_{counter}{ext}")
        counter += 1
    return target_path

# --- CORE LOGIC ---

def worker_task(img_path, visual_prompt, target_subjects_list):
    filename = os.path.basename(img_path)
    try:
        vision_llm = ChatOllama(model=VISUAL_MODEL_NAME, num_predict=VISUAL_TOKEN_LIMIT)
        base64_image = encode_image_to_base64(img_path)
        message = HumanMessage(content=[
            {"type": "text", "text": visual_prompt},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{base64_image}"}
        ])
        description = vision_llm.invoke([message]).content.strip().lower()

        judge_llm = ChatOllama(model=JUDGE_MODEL_NAME, num_predict=JUDGE_TOKEN_LIMIT)
        judge_prompt = (
            f"You are a highly skeptical and precise image classifier.\n\n"
            f"RULES:\n"
            f"1. SEMANTIC MAPPING: Map descriptions to categories.\n"
            f"2. SKEPTICISM: If the image is a document, receipt, or inanimate object, return 'none'.\n"
            f"3. STRICT OUTPUT: Return ONLY the category name or 'none'.\n\n"
            f"CATEGORIES: {', '.join(target_subjects_list)}\n"
            f"DESCRIPTION: {description}"
        )
                
        judgment_raw = judge_llm.invoke([judge_prompt]).content.strip().lower()
        
        matches = []
        if 'none' not in judgment_raw:
            potential_matches = [m.strip() for m in judgment_raw.split(',')]
            for p in potential_matches:
                if p in target_subjects_list:
                    matches.append(p)

        best_match = max(matches, key=len) if matches else None

        return {
            "status": "SUCCESS",
            "filename": filename,
            "img_path": img_path,
            "ai_description": description,
            "best_match": best_match
        }
    except Exception as e:
        error_msg = str(e).lower()
        token_keywords = ["token", "limit", "context", "length", "exceeded"]
        is_token_limit_error = any(kw in error_msg for kw in token_keywords)

        return {
            "status": "ERROR",
            "filename": filename,
            "img_path": img_path,
            "ai_description": str(e),
            "is_token_limit": is_token_limit_error
        }

def main():
    knowledge_folder, target_folder, raw_input_string, db_dir, copy_videos, copy_gifs, copy_unsupported = get_user_inputs()
    
    if not knowledge_folder or not target_folder or not db_dir: 
        print("Operation cancelled or a required folder was not selected.")
        return

    target_subjects = [s.strip().lower() for s in raw_input_string.split(',') if s.strip()]
    if not target_subjects: 
        print("No search criteria provided. Exiting.")
        return

    image_files, video_files, gif_files, other_files = scan_folder_contents(knowledge_folder)
    
    if not os.path.exists(target_folder): 
        os.makedirs(target_folder)

    # --- INITIALIZE LOGGERS ---
    csv_log_path = os.path.join(target_folder, "process_log.csv")
    session_logger = SessionLogger(csv_log_path)

    # --- PRE-PROCESS VIDEOS/GIFS/UNSUPPORTED ---
    if copy_videos and video_files:
        video_folder = os.path.join(target_folder, "Videos")
        if not os.path.exists(video_folder): os.makedirs(video_folder)
        for v_path in video_files:
            shutil.copy2(v_path, get_unique_destination(video_folder, os.path.basename(v_path)))

    if copy_gifs and gif_files:
        gif_folder = os.path.join(target_folder, "GIFs")
        if not os.path.exists(gif_folder): os.makedirs(gif_folder)
        for g_path in gif_files:
            shutil.copy2(g_path, get_unique_destination(gif_folder, os.path.basename(g_path)))

    if copy_unsupported and other_files:
        unsupported_folder = os.path.join(target_folder, "Unsupported Files")
        if not os.path.exists(unsupported_folder): os.makedirs(unsupported_folder)
        for up_path in other_files:
            shutil.copy2(up_path, get_unique_destination(unsupported_folder, os.path.basename(up_path)))

    if not image_files: 
        print("No valid images found. Exiting.")
        return

    # --- STATE TRACKER INITIALIZATION ---
    db_filename = f"sort_state_{os.path.basename(knowledge_folder.rstrip('/'))}.db"
    full_db_path = os.path.join(db_dir, db_filename)
    
    print(f"[!] Initializing Database: {full_db_path}")
    tracker = StateTracker(full_db_path)
    
    print(f"[!] Ingesting {len(image_files)} files into manifest...")
    tracker.add_files_from_scan(image_files)
    
    queue = tracker.get_pending_files()
    if not queue:
        print("[!] No new images to process. All files are already processed/sorted.")
        return

    print("\n==================================================")
    print(f"QUEUE SIZE: {len(queue)} | TOTAL KNOWN: {len(image_files)}")
    print(f"Vision: {VISUAL_MODEL_NAME} | Judge: {JUDGE_MODEL_NAME}")
    print("==================================================")
    print(f"[!] SEARCHING FOR: {', '.join(target_subjects)}\n")

    vision_prompt = "Provide a detailed description of this image. Include colors, specific objects, and their characteristics."

    worker_with_context = partial(worker_task, visual_prompt=vision_prompt, target_subjects_list=target_subjects)

    with multiprocessing.Pool(processes=MAX_WORKERS) as pool:
        cancel_window, cancel_state = create_cancel_window()
        
        try:
            result_generator = pool.imap_unordered(worker_with_context, queue)
            completed_count = 0
            
            while completed_count < len(queue):
                cancel_window.update()
                if cancel_state["requested"]:
                    print("\n[!] Cancellation Requested. Terminating processes...")
                    pool.terminate()
                    break

                try:
                    result = next(result_generator)
                    completed_count += 1
                    
                    filename = result['filename']
                    img_path = result['img_path']
                    ai_desc = result['ai_description']

                    if result['status'] == "SUCCESS":
                        best_match = result['best_match']
                        if best_match:
                            folder_name = best_match.title()
                            subject_folder = os.path.join(target_folder, folder_name)
                            if not os.path.exists(subject_folder): os.makedirs(subject_folder)
                            shutil.copy2(img_path, get_unique_destination(subject_folder, filename))
                            tracker.mark_success(img_path, best_match, ai_desc)
                            
                            # Log to CSV
                            session_logger.log_event(filename, "SUCCESS", ai_desc, best_match)
                        else:
                            other_folder = os.path.join(target_folder, "Other")
                            if not os.path.exists(other_folder): os.makedirs(other_folder)
                            shutil.copy2(img_path, get_unique_destination(other_folder, filename))
                            tracker.mark_success(img_path, "NONE", ai_desc)
                            
                            # Log to CSV
                            session_logger.log_event(filename, "SUCCESS", ai_desc, "NONE")
                    else:
                        # --- ERROR HANDLING ---
                        error_folder = os.path.join(target_folder, "Errors")
                        if not os.path.exists(error_folder): os.makedirs(error_folder)
                        shutil.copy2(img_path, get_unique_destination(error_folder, filename))

                        # --- VERBOSE ERROR PRINTING ---
                        print(f"\n[!] ERROR: {filename} | Details: {ai_desc}")

                        # Log to CSV
                        session_logger.log_event(filename, "ERROR", ai_desc, "N/A")

                        if result.get('is_token_limit'):
                            tracker.mark_success(img_path, "NONE_TOKEN_LIMIT", f"Token limit error: {ai_desc}")
                        else:
                            tracker.mark_error(img_path, ai_desc)

                    print(f"[{completed_count}/{len(queue)}] Finished: {filename}", end="\r")

                except StopIteration:
                    break
                except Exception as e:
                    print(f"\n[!] Unexpected error: {e}")
                    break

                time.sleep(0.05)

        except KeyboardInterrupt:
            print("\n[!] Interrupted.")
        finally:
            cancel_window.destroy()
            pool.close()
            pool.join()

    final_stats = tracker.get_stats()
    print("\n==================================================")
    print("MISSION COMPLETE" if not cancel_state["requested"] else "SEARCH CANCELLED")
    print(f"Stats: {final_stats}")
    print(f"Results saved in: {target_folder}")
    print(f"Database located at: {full_db_path}")
    print(f"Audit Log created at: {csv_log_path}")
    print("==================================================\n")

if __name__ == "__main__":
    main()
