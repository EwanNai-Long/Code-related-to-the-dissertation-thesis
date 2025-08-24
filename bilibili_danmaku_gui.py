import tkinter as tk
from tkinter import ttk, messagebox
import requests
import time
import pandas as pd
import os

# ========= Main Collection Logic ==========
def start_danmaku_capture(room_id):
    save_path = "/Users/apple/Desktop/BigData"
    os.makedirs(save_path, exist_ok=True)
    excel_path = os.path.join(save_path, "danmaku_records.xlsx")

    # Initialization
    if os.path.exists(excel_path):
        df = pd.read_excel(excel_path, engine='openpyxl')
    else:
        df = pd.DataFrame(columns=['Nickname', 'Danmaku Content', 'Time'])

    existing_times = set(df['Time'].astype(str).tolist())

    try:
        print(f"🎬 Collecting danmaku from livestream room {room_id}...")
        while True:
            headers = {
                'User-agent': 'Mozilla/5.0'
            }

            url = f'https://api.live.bilibili.com/xlive/web-room/v1/dM/gethistory?roomid={room_id}&room_type=0'
            response = requests.get(url=url, headers=headers)

            try:
                data = response.json()
                room_data = data.get('data', {}).get('room', [])

                if not room_data:
                    print(f"[{time.strftime('%H:%M:%S')}] ⚠️ No new danmaku currently")

                new_rows = []

                for index in room_data:
                    content = index.get('text', '(No Content)')
                    name = index.get('nickname', index.get('uname', 'Anonymous'))
                    date = index.get('timeline', 'Unknown Time')

                    if str(date) in existing_times:
                        continue

                    print(f"[{time.strftime('%H:%M:%S')}] {name}: {content}")
                    new_rows.append({'Nickname': name, 'Danmaku Content': content, 'Time': date})
                    existing_times.add(str(date))

                if new_rows:
                    df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
                    df.to_excel(excel_path, index=False, engine='openpyxl')

                time.sleep(1)

            except Exception as e:
                print("⚠️ Failed to parse API:", e)
                time.sleep(3)

    except KeyboardInterrupt:
        print("✅ Collection manually terminated, data saved.")


# ========= GUI Logic ==========
def start_program():
    room_id = room_id_entry.get().strip()
    if not room_id.isdigit():
        messagebox.showerror("Error", "Please enter a valid livestream room ID (numbers only)")
        return
    root.destroy()
    start_danmaku_capture(room_id)


# ========= Tkinter GUI ==========
root = tk.Tk()
root.title("Bilibili Danmaku Collection System")
root.geometry("600x400")
root.configure(bg="#F7F7F7")

# Title
title = tk.Label(root, text="Bilibili Danmaku Collection System", font=("Microsoft YaHei", 20, "bold"), fg="#333", bg="#F7F7F7")
title.pack(pady=30)

# Subtitle
subtitle = tk.Label(root, text="Enter the livestream room ID to start collecting danmaku", font=("Microsoft YaHei", 12), bg="#F7F7F7", fg="#666")
subtitle.pack()

# Entry Label
entry_label = tk.Label(root, text="Room ID:", font=("Microsoft YaHei", 11), bg="#F7F7F7", fg="#333")
entry_label.pack(pady=10)

# Entry Box
room_id_entry = ttk.Entry(root, width=30, font=("Microsoft YaHei", 11))
room_id_entry.pack()

# Start Button
start_button = ttk.Button(root, text="Start Collection", command=start_program)
start_button.pack(pady=30)

# Footer Developer Info
footer = tk.Label(root, text="Developer: Ewan Jiang", font=("Microsoft YaHei", 9), fg="#999", bg="#F7F7F7")
footer.pack(side="bottom", pady=10)

root.mainloop()
