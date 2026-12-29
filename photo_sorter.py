import base64
import os
import glob
import shutil
import io
import csv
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

def get_user_inputs():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    
    source_folder = None
    destination_parent = None
    sub_folder_name = "Sorted Photos"
    target_subjects_input = ""
    
    try:
        # 1. Select Source
        source_folder = filedialog.askdirectory(title="Select the folder containing images you want to sort")
        if not source_folder:
            return None, None, None, None

        # 2. Select Destination Parent
        destination_parent = filedialog.askdirectory(title="Select the folder WHERE YOU WANT TO STORE the results")
        if not destination_parent:
            return None, None, None, None

        # 3. Name the sub-folder inside that destination
        name_input = simpledialog.askstring("Folder Name", "What should the master results folder be named?", initialvalue=sub_folder_name)
        if name_input: 
            sub_folder_name = name_input

        # 4. Search criteria
        keywords_input = simpledialog.askstring("Search Criteria", "What are you looking for? (e.g., 'brown dog, blue car')", initialvalue="")
        if keywords_input: 
            target_subjects_input = keywords_input
            
    finally:
        root.quit()
        root.destroy()
        
    return source_folder, destination_parent, sub_folder_name, target_subjects_input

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
    """
    Recursively crawls the directory. 
    Returns: (list of images, list of videos, list of gifs, list of other unsupported files)
    """
    if not os.path.exists(folder_path): return [], [], [], []
    image_paths = []
    video_paths = []
    gif_paths = []
    unsupported_paths = []
    
    print(f"--- Starting Scan of: {folder_path} ---")
    
    for root, _, files in os.walk(folder_path):
        for file in files:
            # 1. Skip macOS sidecar files
            if file.startswith('._'):
                continue
                
            full_path = os.path.join(root, file)
            ext = file.lower()
            
            # 2. Check if file is Image
            if any(ext.endswith(e) for e in SUPPORTED_EXTENSIONS):
                image_paths.append(full_path)
            # 3. Check if file is Video
            elif any(ext.endswith(e) for e in VIDEO_EXTENSIONS):
                video_paths.append(full_path)
            # 4. Check if file is GIF
            elif any(ext.endswith(e) for e in GIF_EXTENSIONS):
                gif_paths.append(full_path)
            # 5. Everything else
            else:
                unsupported_paths.append(full_path)
                
    print(f"\n[!] SCAN COMPLETE:")
    print(f"    - Valid Images: {len(image_paths)}")
    print(f"    - Videos:        {len(video_paths)}")
    print(f"    - GIFs:          {len(gif_paths)}")
    print(f"    - Other:         {len(unsupported_paths)}\n")
    
    return image_paths, video_paths, gif_paths, unsupported_paths

def get_unique_destination(directory, filename):
    name, ext = os.path.splitext(filename)
    counter = 1
    target_path = os.path.join(directory, filename)
    
    while os.path.exists(target_path):
        target_path = os.path.join(directory, f"{name}_{counter}{ext}")
        counter += 1
    return target_path

def worker_task(img_path, visual_prompt, target_subjects_list):
    filename = os.path.basename(img_path)
    try:
        vision_llm = ChatOllama(model=VISUAL_MODEL_NAME)
        base64_image = encode_image_to_base64(img_path)
        message = HumanMessage(content=[
            {"type": "text", "text": visual_prompt},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{base64_image}"}
        ])
        description = vision_llm.invoke([message]).content.strip().lower()

        judge_llm = ChatOllama(model=JUDGE_MODEL_NAME)
        
        # --- IMPROVED PROMPT START ---
        # We changed the role to 'expert classifier' and told it to map 'concepts' 
        # rather than looking for 'exact keywords'.
        judge_prompt = (
            f"You are an expert image classification engine. Your task is to analyze a description "
            f"and determine which of the provided categories it best fits into.\n\n"
            f"RULES:\n"
            f"1. Use semantic reasoning: map descriptions to categories even if the exact words are not present "
            f"(e.g., if the description mentions a 'puppy', it belongs in the 'dog' category).\n"
            f"2. If the description does not clearly match any of the provided categories, you MUST respond with exactly one word: 'none'.\n"
            f"3. Your response must be ONLY the name of the category or the word 'none'. Do not provide explanations or extra text.\n\n"
            f"CATEGORIES: {', '.join(target_subjects_list)}\n"
            f"DESCRIPTION: {description}"
        )
        # --- IMPROVED PROMPT END ---
        
        judgment_raw = judge_llm.invoke([judge_prompt]).content.strip().lower()
        
        matches = []
        if 'none' not in judgment_raw:
            # We still split by comma just in case the model provides a list, 
            # but the new prompt encourages a single best fit.
            potential_matches = [m.strip() for m in judgment_raw.split(',')]
            for p in potential_matches:
                if p in target_subjects_list:
                    matches.append(p)

        best_match = None
        if matches:
            # We keep this logic as a safety net, though the prompt now asks for the best fit.
            best_match = max(matches, key=len)

        return {
            "status": "SUCCESS",
            "filename": filename,
            "img_path": img_path,
            "ai_description": description,
            "best_match": best_match,
            "error": None
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "filename": filename,
            "img_path": img_path,
            "ai_description": str(e),
            "error": str(e)
        }


def main():
    knowledge_folder, destination_parent, sub_folder_name, raw_input_string = get_user_inputs()
    
    if not knowledge_folder or not destination_parent: 
        print("Operation cancelled or folder has not been selected.")
        return

    target_subjects = [s.strip().lower() for s in raw_input_string.split(',') if s.strip()]
    if not target_subjects: 
        print("No search criteria provided. Exiting.")
        return

    # 1. Scan for images, videos, gifs, and other files
    image_files, video_files, gif_files, other_files = scan_folder_contents(knowledge_folder)
    
    base_saved_folder = os.path.join(destination_parent, sub_folder_name)
    if not os.path.exists(base_saved_folder): 
        os.makedirs(base_saved_folder)

    # --- STEP 2: HANDLE VIDEOS ---
    if video_files:
        print(f"[!] Copying {len(video_files)} video files to 'Videos' folder...")
        video_folder = os.path.join(base_saved_folder, "Videos")
        if not os.path.exists(video_folder): os.makedirs(video_folder)
        for v_path in video_files:
            dest_path = get_unique_destination(video_folder, os.path.basename(v_path))
            shutil.copy2(v_path, dest_path)
        print("[!] Video copy complete.\n")

    # --- STEP 3: HANDLE GIFS ---
    if gif_files:
        print(f"[!] Copying {len(gif_files)} GIF files to 'GIFs' folder...")
        gif_folder = os.path.join(base_saved_folder, "GIFs")
        if not os.path.exists(gif_folder): os.makedirs(gif_folder)
        for g_path in gif_files:
            dest_path = get_unique_destination(gif_folder, os.path.basename(g_path))
            shutil.copy2(g_path, dest_path)
        print("[!] GIF copy complete.\n")

    # --- STEP 4: HANDLE UNSUPPORTED/OTHER (Prompt user first) ---
    if other_files:
        dialog_root = tk.Tk()
        dialog_root.withdraw()
        dialog_root.attributes("-topmost", True)
        user_wants_to_continue = messagebox.askokcancel(
            "Notice", 
            f"There are {len(other_files)} files that are neither images, videos, nor gifs.\n"
            f"These will be copied to an 'Unsupported Files' folder.\n\n"
            f"Do you want to continue?"
        )
        dialog_root.destroy()
        
        if not user_wants_to_continue:
            print("Operation cancelled by user due to unknown file types.")
            return

        print(f"[!] Copying {len(other_files)} unsupported files...")
        unsupported_folder = os.path.join(base_saved_folder, "Unsupported Files")
        if not os.path.exists(unsupported_folder): os.makedirs(unsupported_folder)
        for up_path in other_files:
            dest_path = get_unique_destination(unsupported_folder, os.path.basename(up_path))
            shutil.copy2(up_path, dest_path)
        print("[!] Unsupported files copied.\n")

    if not image_files: 
        print("No valid images found to process. Exiting.")
        return

    print("\n==================================================")
    print("AI VISION-JUDGE PIPELINE (RECURSIVE MODE)")
    print(f"Vision: {VISUAL_MODEL_NAME} | Judge: {JUDGE_MODEL_NAME}")
    print("==================================================")
    
    print(f"\n[!] SEARCHING FOR: {', '.join(target_subjects)}")
    print(f"[!] PROCESSING {len(image_files)} IMAGES...\n")

    stats = {"found": 0, "skipped": 0, "errors": 0}
    log_file_path = os.path.join(base_saved_folder, "detection_report.csv")
    
    vision_prompt = (
        "Provide a detailed description of this image. "
        "Include colors, specific objects, and their characteristics."
    )

    with open(log_file_path, mode='w', newline='', encoding='utf-8') as csvfile:
        log_writer = csv.writer(csvfile)
        log_writer.writerow(["Timestamp", "Filename", "Found_Subjects", "AI_Description"])

        pool = multiprocessing.Pool(processes=MAX_WORKERS)
        cancel_window, cancel_state = create_cancel_window()
        cancelled = False
        
        try:
            async_results = []
            for img in image_files:
                res = pool.apply_async(worker_task, (img, vision_prompt, target_subjects))
                async_results.append(res)

            completed_count = 0
            
            while async_results:
                cancel_window.update_idletasks()
                cancel_window.update()
                
                if cancel_state["requested"]:
                    print("\n[!] Cancellation Requested. Terminating processes...")
                    cancelled = True
                    pool.terminate() 
                    break

                for i in range(len(async_results) - 1, -1, -1):
                    result_obj = async_results[i]
                    
                    if result_obj.ready():
                        result = result_obj.get()
                        async_results.pop(i) 
                        completed_count += 1
                        
                        filename = result['filename']
                        img_path = result['img_path']
                        ai_desc = result['ai_description']

                        print(f"[{completed_count}/{len(image_files)}] Finished: {filename}", end="\r")

                        if result['status'] == "SUCCESS":
                            best_match = result['best_match']
                            
                            if best_match:
                                stats["found"] += 1
                                folder_name = best_match.title()
                                subject_folder = os.path.join(base_saved_folder, folder_name)
                                if not os.path.exists(subject_folder): os.makedirs(subject_folder)
                                
                                dest_path = get_unique_destination(subject_folder, filename)
                                shutil.copy2(img_path, dest_path)
                                
                                log_writer.writerow([datetime.now(), filename, best_match, ai_desc])
                            else:
                                stats["skipped"] += 1
                                other_folder = os.path.join(base_saved_folder, "Other")
                                if not os.path.exists(other_folder): os.makedirs(other_folder)
                                
                                dest_path = get_unique_destination(other_folder, filename)
                                shutil.copy2(img_path, dest_path)
                                
                                log_writer.writerow([datetime.now(), filename, "NONE", ai_desc])
                        else:
                            print(f"\n[!] Error on {filename}: {result['error']}")
                            log_writer.writerow([datetime.now(), filename, "ERROR", result['error']])
                            stats["errors"] += 1

                import time
                time.sleep(0.1)

        except KeyboardInterrupt:
            cancelled = True
            pool.terminate()
        finally:
            cancel_window.destroy()
            pool.close()
            pool.join()

    print("\n==================================================")
    print("SEARCH CANCELLED" if cancelled else "MISSION COMPLETE")
    print(f"Found: {stats['found']} | Other: {stats['skipped']} | Errors: {stats['errors']}")
    print(f"Results saved in: {base_saved_folder}")
    print("==================================================\n")

if __name__ == "__main__":
    main()
