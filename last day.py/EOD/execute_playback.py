def execute_playback(driver, command):
    target = INTENT_MAP.get(command, "Peelings")
    print(f"\n📡 Processing: {target}")
    
    # Direct search URL bypasses the need for search bar interaction
    driver.get(f"https://www.jiosaavn.com/search/{target.replace(' ', '+')}")
    time.sleep(6) # Wait for page to fully load
    
    try:
        # 1. Click the first song result directly
        # This selector is very broad: it clicks the first link that contains a song URL
        song_links = driver.find_elements(By.CSS_SELECTOR, "a[href*='/song/']")
        if song_links:
            driver.execute_script("arguments[0].click();", song_links[0])
            print("✅ Song clicked.")
            time.sleep(5)
        
        # 2. Force Play
        driver.execute_script("var p = document.querySelector('.js-play-button, [title=\"Play\"]'); if(p) p.click();")
        
        # 3. 3-SONG LOOP
        for i in range(1, 4):
            print(f"▶️ Playing song for {i}...")
            time.sleep(7)
            print("⏭️ Skipping...")
            driver.execute_script("""
                var btn = document.querySelector('[title="Next"], .icon-next, .player-next, button[aria-label="Next"]');
                if(btn) btn.click();
            """)
            time.sleep(4)
            
    except Exception as e:
        print(f"⚠️ Error: {e}")