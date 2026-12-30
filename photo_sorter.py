import base64
import os
import glob
import shutil
import io
import csv
import sqlite3
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
from datetime import datetime
from PIL import Image
import pillow_heif
import multiprocessing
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
MAX_WORKERS = 4 

VISUAL_TOKEN_LIMIT = 512
JUDGE_TOKEN_LIMIT = 20

# --- STATE MANAGEMENT ---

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
        """Adds files as PENDING if they don't exist in the DB."""
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO files (path, filename, status) VALUES (?, ?, ?)",
                [(f, os.path.basename(f), 'PENDING') for f in file_list]
            )
            conn.commit()

    def get_pending_files(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT path FROM files WHERE status = 'PENDING'")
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
    destination_parent = None
    sub_folder_name = "Sorted Photos"
    target_subjects_input = ""
    db_dir = None
    
    try:
        # 1. Select Source
        messagebox.showinfo("Step 1", "In the next window, select the folder containing images you want to sort.")
        source_folder = filedialog.askdirectory(title="Select the folder containing images you want to sort")
        if not source_folder: return None, None, None, None, None

        # 2. Select Destination Parent
        messagebox.showinfo("Step 2", "In the next window, select the folder WHERE YOU WANT TO STORE the results.")
        destination_parent = filedialog.askdirectory(title="Select the folder WHERE YOU WANT TO STORE the results")
        if not destination_parent: return None, None, None, None, None

        # 3. Name the sub-folder
        messagebox.showinfo("Step 3", "In the next window, enter the name for your results folder.")
        name_input = simpledialog.askstring("Folder Name", "What should the master results folder be named?", initialvalue=sub_folder_name)
        if name_input: 
            sub_folder_name = name_input

        # 4. Search criteria
        messagebox.showinfo("Step 4", "In the next window, enter your search criteria (e.g., 'brown dog, blue car').")
        keywords_input = simpledialog.askstring("Search Criteria", "What are you looking for? (e.g., 'brown dog, blue car')", initialvalue="")
        if keywords_input: 
            target_subjects_input = keywords_input
            
        # 5. Select Database Directory
        messagebox.showinfo("Step 5", "In the next window, select the folder WHERE THE DATABASES should live.")
        db_dir = filedialog.askdirectory(title="Select the folder WHERE THE DATABASES should live")
        if not db_dir: return None, None, None, None, None
            
    finally:
        root.quit()
        root.destroy()
        
    return source_folder, destination_parent, sub_folder_name, target_subjects_input, db_dir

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
        # DETECT TOKEN LIMIT ERRORS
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
    knowledge_folder, destination_parent, sub_folder_name, raw_input_string, db_dir = get_user_inputs()
    
    if not knowledge_folder or not destination_parent or not db_dir: 
        print("Operation cancelled or a required folder was not selected.")
        return

    target_subjects = [s.strip().lower() for s in raw_input_string.split(',') if s.strip()]
    if not target_subjects: 
        print("No search criteria provided. Exiting.")
        return

    image_files, video_files, gif_files, other_files = scan_folder_contents(knowledge_folder)
    base_saved_folder = os.path.join(destination_parent, sub_folder_name)
    if not os.path.exists(base_saved_folder): 
        os.makedirs(base_saved_folder)

    # --- PRE-PROCESS VIDEOS/GIFS ---
    if video_files:
        video_folder = os.path.join(base_saved_folder, "Videos")
        if not os.path.exists(video_folder): os.makedirs(video_folder)
        for v_path in video_files:
            shutil.copy2(v_path, get_unique_destination(video_folder, os.path.basename(v_path)))

    if gif_files:
        gif_folder = os.path.join(base_saved_folder, "GIFs")
        if not os.path.exists(gif_folder): os.makedirs(gif_folder)
        for g_path in gif_files:
            shutil.copy2(g_path, get_unique_destination(gif_folder, os.path.basename(g_path)))

    if other_files:
        dialog_root = tk.Tk()
        dialog_root.withdraw()
        dialog_root.attributes("-topmost", True)
        user_wants_to_continue = messagebox.askokcancel("Notice", f"Copy {len(other_files)} unsupported files to 'Unsupported' folder?")
        dialog_root.destroy()
        if user_wants_to_continue:
            unsupported_folder = os.path.join(base_saved_folder, "Unsupported Files")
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

    # Using a context manager for the pool
    with multiprocessing.Pool(processes=MAX_WORKERS) as pool:
        cancel_window, cancel_state = create_cancel_window()
        
        # Helper to wrap the worker task for imap_unordered
        def task_wrapper(path):
            return worker_task(path, vision_prompt, target_subjects)

        try:
            # imap_unordered is a generator: highly efficient with file descriptors
            result_generator = pool.imap_unordered(task_wrapper, queue)
            completed_count = 0
            
            while completed_count < len(queue):
                cancel_window.update()
                if cancel_state["requested"]:
                    print("\n[!] Cancellation Requested. Terminating processes...")
                    pool.terminate()
                    break

                try:
                    # Fetch next result from the generator
                    result = next(result_generator)
                    completed_count += 1
                    
                    filename = result['filename']
                    img_path = result['img_path']
                    ai_desc = result['ai_description']

                    if result['status'] == "SUCCESS":
                        best_match = result['best_match']
                        if best_match:
                            folder_name = best_match.title()
                            subject_folder = os.path.join(base_saved_folder, folder_name)
                            if not os.path.exists(subject_folder): os.makedirs(subject_folder)
                            shutil.copy2(img_path, get_unique_destination(subject_folder, filename))
                            tracker.mark_success(img_path, best_match, ai_desc)
                        else:
                            other_folder = os.path.join(base_saved_folder, "Other")
                            if not os.path.exists(other_folder): os.makedirs(other_folder)
                            shutil.copy2(img_path, get_unique_destination(other_folder, filename))
                            tracker.mark_success(img_path, "NONE", ai_desc)
                    else:
                        # CHECK IF ERROR WAS DUE TO TOKEN LIMIT
                        if result.get('is_token_limit'):
                            other_folder = os.path.join(base_saved_folder, "Other")
                            if not os.path.exists(other_folder): os.makedirs(other_folder)
                            shutil.copy2(img_path, get_unique_destination(other_folder, filename))
                            # Mark as success so we don't retry this file in the next run
                            tracker.mark_success(img_path, "NONE_TOKEN_LIMIT", f"Token limit error: {ai_desc}")
                        else:
                            tracker.mark_error(img_path, ai_desc)
                            print(f"\n[!] Error on {filename}: {ai_desc}")

                    print(f"[{completed_count}/{len(queue)}] Finished: {filename}", end="\r")

                except StopIteration:
                    break
                except Exception as e:
                    print(f"\n[!] Unexpected error: {e}")
                    break

                import time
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
    print(f"Results saved in: {base_saved_folder}")
    print(f"Database located at: {full_db_path}")
    print("==================================================\n")

if __name__ == "__main__":
    main()
