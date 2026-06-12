"""
🧠 SYNAPTIMESH - TASK 3 (Refactored for Windows Reliability)
Architecture: EEG → JSON Middleware → OS Global Media Controller
Target: Universal OS Media Control (Reliability Optimized for Viva)
"""
import json
import time
import itertools
import keyboard as kb  # Using the more robust 'keyboard' library

# -------------------------------------------------------
# Global OS Media Key Mapping (String based for 'keyboard' lib)
# -------------------------------------------------------
COMMAND_MAP = {
    "Push": ("Play/Pause", "play/pause"),
    "Left": ("Previous Track", "previous track"),
    "Right": ("Next Track", "next track"),
    "Lift": ("Volume Up", "volume up"),
    "Drop": ("Volume Down", "volume down"),
    "Pull": ("Mute / Unmute", "volume mute")
}

# -------------------------------------------------------
# Execute Hardware Action
# -------------------------------------------------------
def execute_hardware_command(media_key_name):
    try:
        # Sends the media key event to the OS
        kb.send(media_key_name)
        return "Executed"
    except Exception as e:
        return f"Failed: {str(e)}"

# -------------------------------------------------------
# Main Controller Logic
# -------------------------------------------------------
def main():
    INPUT_JSON = r"C:\Users\AB Lab 15\Downloads\spiont3\final_commands_per_sample.json"
    AUDIT_LOG_FILE = r"C:\Users\AB Lab 15\Downloads\spiont3\synaptimesh_audit_trail.json"
    
    try:
        with open(INPUT_JSON, "r") as f:
            records = json.load(f)
    except FileNotFoundError:
        print(f"❌ Error: Could not find {INPUT_JSON}")
        return

    if not records:
        print("⚠️ No records found in the JSON file.")
        return

    print("\n🧠 SynaptiMesh Global Media Controller Started (Enhanced Mode)")
    print("📋 VIVA DEMO INSTRUCTIONS:")
    print("1. Open JioSaavn (or any media player).")
    print("2. Ensure the media player is NOT minimized (keep it visible).")
    print("🛑 TO STOP: Click this terminal and press Ctrl + C.")
    print("\n🎧 Executing Brain Commands via Hardware Integration...\n" + "-"*50)
    time.sleep(3) 

    last_command = None
    COOLDOWN = 2  # Slightly reduced for a smoother demo
    audit_trail = []

    try:
        for record in itertools.cycle(records):
            command = record.get("command")
            confidence = record.get("confidence", 0)

            # Confidence Filter
            if confidence < 0.80:
                continue

            # Execute if command is new
            if command != "Neutral" and command != last_command:
                
                mapping = COMMAND_MAP.get(command)
                
                if mapping:
                    action_name, media_key_name = mapping
                    
                    # Execute via Hardware Key
                    status = execute_hardware_command(media_key_name)
                    
                    # Build Audit Log
                    log_entry = {
                        "brain_command": command,
                        "confidence": round(confidence, 4),
                        "system_action": action_name,
                        "status": status
                    }
                    
                    print(json.dumps(log_entry, indent=2))
                    audit_trail.append(log_entry)
                    last_command = command
                    
                    time.sleep(COOLDOWN)
                    
    except KeyboardInterrupt:
        print("\n\n🛑 Manual Override Triggered (Ctrl+C). Stopping BCI stream...")

    with open(AUDIT_LOG_FILE, "w") as f:
        json.dump(audit_trail, f, indent=4)
        
    print(f"\n✅ Session Complete. Audit trail saved to:\n{AUDIT_LOG_FILE}")

if __name__ == "__main__":
    main()