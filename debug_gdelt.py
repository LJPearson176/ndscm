from gdeltdoc import GdeltDoc, Filters
import pandas as pd

def debug_gdelt():
    print("🐞 Debugging GDELT Connectivity...")
    gd = GdeltDoc()
    
    # Minimal Query
    f = Filters(
        keyword="Taiwan",
        start_date="2024-01-01",
        end_date="2024-01-10"
    )
    
    try:
        ts = gd.timeline_search("timelinevol", f)
        print("Success!")
        print(ts.head())
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    debug_gdelt()
