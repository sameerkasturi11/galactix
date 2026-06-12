import json
import time
import pygame

def execute_offline_fallback():
    try:
        # Read the exact same JSON middleware output
        with open("synaptimesh_intent.json", "r") as file:
            data = json.load(file)
            
        song_name = data["recommendation"]["song"]
        print(f"Intent received: {data['intent']['action']}")
        print(f"Target Resource: {song_name} (Offline Fallback Mode)")
        print("Executing local media resolution...")

        # Boot local media player
        pygame.mixer.init()
        # IMPORTANT: Make sure you have a file named test_song.mp3 in the same folder!
        pygame.mixer.music.load("test_song.mp3") 
        pygame.mixer.music.play()
        
        print(f"Success: Offline playback initiated for '{song_name}'!")
        
        # Keep script running while song plays
        while pygame.mixer.music.get_busy():
            time.sleep(1)
            
    except FileNotFoundError:
        print("Error: Could not find 'synaptimesh_intent.json'. Make sure you ran the JSON generator first!")
    except Exception as e:
        print(f"Execution failed. Error: {e}")

if __name__ == "__main__":
    execute_offline_fallback()