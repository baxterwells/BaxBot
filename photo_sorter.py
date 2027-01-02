import base64
import os
import shutil
import io
import sqlite3
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image
import subprocess
import time
import pillow_heif
import multiprocessing
import csv
from functools import partial
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from tqdm import tqdm 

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
        # Check if file exists to determine whether to write header
        file_exists = os.path.isfile(csv_path)
        with open(self.csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['filename', 'status', 'description', 'best_match'])

    def log_event(self, filename, status, description, best_match):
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
            cursor = conn.execute("SELECT path FROM files WHERE status = 'PENDING' OR status = 'ERROR' OR status LIKE 'ERR_%'")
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
                "UPDATE files SET status = ?, description = ? WHERE path = ?",
                ('ERROR', description, path)
            )
            conn.commit()

    def get_stats(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT status, COUNT(*) FROM files GROUP BY status")
            return dict(cursor.fetchall())

# --- GUI SETTINGS WINDOW ---

class SettingsWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Photo Sorter Configuration")
        self.geometry("600x650")
        self.resizable(False, False)
        
        # Variables
        self.src_dir = tk.StringVar()
        self.dest_dir = tk.StringVar()
        self.db_dir = tk.StringVar()
        self.folder_mode = tk.IntVar(value=0) # 0: Current, 1: Subfolder
        self.subfolder_name = tk.StringVar()
        self.copy_videos = tk.BooleanVar(value=False)
        self.copy_gifs = tk.BooleanVar(value=False)
        self.copy_unsupported = tk.BooleanVar(value=False)
        self.keywords = tk.StringVar()
        
        self.confirmed = False
        self._build_ui()

    def _build_ui(self):
        container = ttk.Frame(self, padding="20")
        container.pack(fill="both", expand=True)

        # Helper to create labeled rows
        def create_row(parent, label_text, var, row_idx, is_path=True):
            ttk.Label(parent, text=label_text, font=('Helvetica', 10, 'bold')).grid(row=row_idx, column=0, sticky="w", pady=(10, 0))
            entry = ttk.Entry(parent, textvariable=var, width=50)
            entry.grid(row=row_idx+1, column=0, sticky="ew", padx=(0, 5))
            if is_path:
                btn = ttk.Button(parent, text="Browse", command=lambda: self._browse_path(var))
                btn.grid(row=row_idx+1, column=1)
            return row_idx + 2

        # 1. Source
        row = create_row(container, "Directory of Photos to be Sorted:", self.src_dir, 0)
        
        # 2. Destination
        row = create_row(container, "Directory where Photos will be Stored:", self.dest_dir, row)

        # 3. Folder Mode
        row += 1
        ttk.Label(container, text="Folder Setup:", font=('Helvetica', 10, 'bold')).grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Radiobutton(container, text="Use Current Folder", variable=self.folder_mode, value=0).grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Radiobutton(container, text="Create New Sub-folder", variable=self.folder_mode, value=1).grid(row=row, column=0, sticky="w", padx=20)
        row += 1
        self.sub_entry = ttk.Entry(container, textvariable=self.subfolder_name)
        self.sub_entry.grid(row=row, column=0, sticky="ew", pady=(0, 10))
        # Initially hide the subfolder entry
        self.sub_entry.grid_remove()

        # Bind folder_mode change to show/hide subfolder entry
        def toggle_subfolder_entry(*args):
            if self.folder_mode.get() == 1:
                self.sub_entry.grid()
            else:
                self.sub_entry.grid_remove()

        self.folder_mode.trace_add('write', toggle_subfolder_entry)

        # 4. Database
        row += 1
        row = create_row(container, "Directory of Databases:", self.db_dir, row)

        # 5. Filetype Choices Heading
        row += 2
        ttk.Label(container, text="Filetype Choices:", font=('Helvetica', 10, 'bold')).grid(row=row, column=0, sticky="w")
        row += 1

        # 6. Checkboxes
        ttk.Checkbutton(container, text="Copy videos?", variable=self.copy_videos).grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Checkbutton(container, text="Copy GIFs?", variable=self.copy_gifs).grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Checkbutton(container, text="Copy unsupported files?", variable=self.copy_unsupported).grid(row=row, column=0, sticky="w")
        row += 1

        # 7. Keywords
        row += 2
        ttk.Label(container, text="Describe what You're Sorting For (e.g. people, dogs):", font=('Helvetica', 10, 'bold')).grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Entry(container, textvariable=self.keywords).grid(row=row, column=0, sticky="ew")
        row += 1

        # Buttons
        btn_frame = ttk.Frame(container)
        btn_frame.grid(row=row, column=0, pady=(30, 10), sticky="e")
        
        ttk.Button(btn_frame, text="Cancel", command=self.destroy).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Confirm", command=self._on_confirm).pack(side="left", padx=5)

    def _browse_path(self, var):
        path = filedialog.askdirectory()
        if path:
            var.set(path)

    def _on_confirm(self):
        # Validation
        if not self.src_dir.get() or not self.dest_dir.get() or not self.db_dir.get():
            messagebox.showerror("Error", "Source, Destination, and Database directories are required.")
            return
        if not self.keywords.get():
            messagebox.showerror("Error", "Please enter search criteria (keywords).")
            return
        if self.folder_mode.get() == 1 and not self.subfolder_name.get():
            messagebox.showerror("Error", "Please provide a name for the sub-folder.")
            return
        
        self.confirmed = True
        self.destroy()

    def get_data(self):
        # Calculate final target path based on radio button choice
        final_target = self.dest_dir.get()
        if self.folder_mode.get() == 1:
            final_target = os.path.join(self.dest_dir.get(), self.subfolder_name.get())

        return {
            "source": self.src_dir.get(),
            "target": final_target,
            "db_dir": self.db_dir.get(),
            "keywords": self.keywords.get(),
            "copy_videos": self.copy_videos.get(),
            "copy_gifs": self.copy_gifs.get(),
            "copy_unsupported": self.copy_unsupported.get()
        }

# --- UTILITIES ---

def create_cancel_window():
    cancel_state = {"requested": False}
    root = tk.Tk()
    root.title("Photo Search")
    root.attributes("-topmost", True)
    root.resizable(False, False)
    def request_cancel(event=None): 
        cancel_state["requested"] = True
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
            ext = os.path.splitext(file)[1].lower()
            if any(ext.endswith(e) for e in SUPPORTED_EXTENSIONS): 
                image_paths.append(full_path)
            elif any(ext.endswith(e) for e in VIDEO_EXTENSIONS): 
                video_paths.append(full_path)
            elif any(ext.endswith(e) for e in GIF_EXTENSIONS): 
                gif_paths.append(full_path)
            else: 
                unsupported_paths.append(full_path)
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

def worker_task(img_path, visual_prompt, target_subjects):
    filename = os.path.basename(img_path)
    
    try:
        base64_image = encode_image_to_base64(img_path)
    except Exception as e:
        return {
            "status": "ERR_CORRUPT",
            "filename": filename,
            "img_path": img_path,
            "ai_description": f"Pillow/Encoding Error: {str(e)}"
        }

    try:
        vision_llm = ChatOllama(model=VISUAL_MODEL_NAME, num_predict=VISUAL_TOKEN_LIMIT)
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
            f"CATEGORIES: {', '.join(target_subjects)}\n"
            f"DESCRIPTION: {description}"
        )
        judgment_raw = judge_llm.invoke([judge_prompt]).content.strip().lower()
        
        matches = []
        if 'none' not in judgment_raw:
            potential_matches = [m.strip() for m in judgment_raw.split(',')]
            for p in potential_matches:
                if p in target_subjects:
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
        err_str = str(e).lower()
        if any(kw in err_str for kw in ["timeout", "timed out", "deadline"]):
            return {
                "status": "ERR_TIMEOUT",
                "filename": filename,
                "img_path": img_path,
                "ai_description": f"LLM Timeout: {err_str}"
            }
        else:
            return {
                "status": "ERR_MODEL",
                "filename": filename,
                "img_path": img_path,
                "ai_description": f"Model Error: {err_str}"
            }

def main():
    # Launch the Unified Settings Window
    app = SettingsWindow()
    app.mainloop()

    # Check if user confirmed or just closed the window
    if not app.confirmed:
        print("Operation cancelled or configuration incomplete.")
        return

    config = app.get_data()
    knowledge_folder = config['source']
    target_folder = config['target']
    raw_input_string = config['keywords']
    db_dir = config['db_dir']
    copy_videos = config['copy_videos']
    copy_gifs = config['copy_gifs']
    copy_unsupported = config['copy_unsupported']

    target_subjects = [s.strip().lower() for s in raw_input_string.split(',') if s.strip()]
    if not target_subjects: 
        print("No search criteria provided. Exiting.")
        return

    image_files, video_files, gif_files, other_files = scan_folder_contents(knowledge_folder)
    if not os.path.exists(target_folder): 
        os.makedirs(target_folder)

    csv_log_path = os.path.join(target_folder, "process_log.csv")
    session_logger = SessionLogger(csv_log_path)

    # --- PRE-PROCESS ---
    if copy_videos and video_files:
        video_folder = os.path.join(target_folder, "Videos")
        if not os.path.exists(video_folder): 
            os.makedirs(video_folder)
        # Count videos in the video folder before copying
        print(f"Copying {len(video_files)} videos to {video_folder}...")
        for v_path in video_files:
            try:
                shutil.copy2(v_path, get_unique_destination(video_folder, os.path.basename(v_path)))
            except Exception as e:
                print(f"Error copying video {v_path}: {e}")
    if copy_gifs and gif_files:
        gif_folder = os.path.join(target_folder, "GIFs")
        if not os.path.exists(gif_folder): 
            os.makedirs(gif_folder)
        print(f"Copying {len(gif_files)} GIFs to {gif_folder}...")
        for g_path in gif_files:
            try:
                shutil.copy2(g_path, get_unique_destination(gif_folder, os.path.basename(g_path)))
            except Exception as e:
                print(f"Error copying gif {g_path}: {e}")
    if copy_unsupported and other_files:
        unsupported_folder = os.path.join(target_folder, "Unsupported Files")
        if not os.path.exists(unsupported_folder): 
            os.makedirs(unsupported_folder)
        print(f"Copying {len(other_files)} unsupported files to {unsupported_folder}...")
        for up_path in other_files:
            try:
                shutil.copy2(up_path, get_unique_destination(unsupported_folder, os.path.basename(up_path)))
            except Exception as e:
                print(f"Error copying unsupported file {up_path}: {e}")

    if not image_files: 
        print("No valid images found. Exiting.")
        return

    db_filename = f"sort_state_{os.path.basename(knowledge_folder.rstrip('/'))}.db"
    full_db_path = os.path.join(db_dir, db_filename)
    tracker = StateTracker(full_db_path)
    tracker.add_files_from_scan(image_files)
    
    queue = tracker.get_pending_files()
    if not queue:
        print("[!] No new images to process.")
        return

    print("\n==================================================")
    print(f"QUEUE SIZE: {len(queue)} | TOTAL KNOWN: {len(image_files)}")
    print(f"Vision: {VISUAL_MODEL_NAME} | Judge: {JUDGE_MODEL_NAME}")
    print("==================================================")
    print(f"[!] SEARCHING FOR: {', '.join(target_subjects)}\n")

    vision_prompt = "Provide a detailed description of this image. Include colors, specific objects, and their characteristics."
    worker_with_context = partial(worker_task, visual_prompt=vision_prompt, target_subjects=target_subjects)

    with multiprocessing.Pool(processes=MAX_WORKERS) as pool:
        cancel_window, cancel_state = create_cancel_window()
        
        pbar = tqdm(total=len(queue), desc="Processing", unit="img", file=sys.stdout, colour='cyan')
        
        try:
            result_generator = pool.imap_unordered(worker_with_context, queue)
            completed_count = 0
            
            while completed_count < len(queue):
                cancel_window.update()
                if cancel_state["requested"]:
                    print("\n[!] Cancellation Requested. Terminating processes...")
                    pool.terminate()
                    pool.join()
                    break

                try:
                    result = next(result_generator)
                    completed_count += 1
                    
                    filename = result['filename']
                    img_path = result['img_path']
                    ai_desc = result['ai_description']
                    status = result['status']

                    if status == "SUCCESS":
                        best_match = result['best_match']
                        if best_match:
                            folder_name = best_match.title()
                            subject_folder = os.path.join(target_folder, folder_name)
                            if not os.path.exists(subject_folder): 
                                os.makedirs(subject_folder)
                            try:
                                shutil.copy2(img_path, get_unique_destination(subject_folder, filename))
                                tracker.mark_success(img_path, best_match, ai_desc)
                                session_logger.log_event(filename, "SUCCESS", ai_desc, best_match)
                            except Exception as e:
                                print(f"Error copying image {img_path}: {e}")
                                tracker.mark_error(img_path, f"Copy Error: {str(e)}")
                        else:
                            other_folder = os.path.join(target_folder, "Other")
                            if not os.path.exists(other_folder): 
                                os.makedirs(other_folder)
                            try:
                                shutil.copy2(img_path, get_unique_destination(other_folder, filename))
                                tracker.mark_success(img_path, "NONE", ai_desc)
                                session_logger.log_event(filename, "SUCCESS", ai_desc, "NONE")
                            except Exception as e:
                                print(f"Error copying image {img_path}: {e}")
                                tracker.mark_error(img_path, f"Copy Error: {str(e)}")
                    else:
                        error_folder = os.path.join(target_folder, "Errors")
                        if not os.path.exists(error_folder): 
                            os.makedirs(error_folder)
                        try:
                            shutil.copy2(img_path, get_unique_destination(error_folder, filename))
                            session_logger.log_event(filename, status, ai_desc, "N/A")
                            tracker.mark_error(img_path, f"{status}: {ai_desc}")
                            print(f"\nError with processing image {filename}: {ai_desc}")
                        except Exception as e:
                            print(f"Error copying error file {img_path}: {e}")
                            tracker.mark_error(img_path, f"Copy Error: {str(e)}")

                    pbar.update(1)
                except StopIteration:
                    break
                except Exception as e:
                    print(f"Unexpected error in processing results: {e}")
                    completed_count += 1

        except KeyboardInterrupt:
            print("\n[!] Interrupted by user")
            pool.terminate()
            pool.join()
        except Exception as e:
            print(f"[!] Unexpected error: {e}")
            pool.terminate()
            pool.join()
        finally:
            pool.close()
            pool.join()

    final_stats = tracker.get_stats()
    print("\n==================================================")
    print("MISSION COMPLETE" if not cancel_state["requested"] else "SEARCH CANCELLED")
    print(f"Stats: {final_stats}")
    print(f"Results saved in: {target_folder}")
    print(f"Audit Log: {csv_log_path}")
    print("==================================================\n")

if __name__ == "__main__":
    main()
