import time
import random
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By

# DIRECT URLS: These are the safest entry points for the demo.
# If these fail, the page itself is down, which is out of our control.
SONG_SEARCH_URLS = {
    "Push": "https://www.jiosaavn.com/search/peelings%20telugu",
    "Pull": "https://www.jiosaavn.com/search/samajavaragamana",
    "Drop": "https://www.jiosaavn.com/search/pushpa%20pushpa"
}

def create_driver():
    options = Options()
    options.add_argument("--start-maximized")
    return webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)

def perform_task(driver, command):
    search_url = SONG_SEARCH_URLS.get(command)
    print(f"\n📡 Navigating to: {search_url}")
    
    try:
        driver.get(search_url)
        time.sleep(6) # Give it ample time to load
        
        # FORCE CLICK FIRST LINK: 
        # By using JS, we ignore ads and overlays that cause "Click Intercepted"
        driver.execute_script("document.querySelectorAll('.o-block__link')[0].click();")
        print("✅ Result force-clicked.")
        
        time.sleep(5)
        
        # FORCE PLAY
        driver.execute_script("var p = document.querySelector('.js-play-button, [title=\"Play\"]'); if(p) p.click();")
        
        # SKIP LOOP
        for i in range(1, 3):
            time.sleep(random.randint(6, 9))
            print(f"⏭️ Triggering Next Track...")
            # Use a broad JS selector that works on every version of the JioSaavn player
            driver.execute_script("""
                var btn = document.querySelector('[title="Next"], .icon-next, .player-next, button[aria-label="Next"]');
                if(btn) btn.click();
            """)
            time.sleep(3)
                
    except Exception as e:
        print(f"⚠️ Error: {e}")

if __name__ == "__main__":
    driver = create_driver()
    for cmd in ["Push", "Pull", "Drop"]:
        perform_task(driver, cmd)
    driver.quit()