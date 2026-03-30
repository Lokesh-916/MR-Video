import cv2
import numpy as np
from pathlib import Path
from core import logger

class MotionFilter:
    """
    Analyzes video motion to determine dynamic frame sampling rates.
    High motion -> Higher FPS
    Low motion -> Lower FPS
    No motion -> Skip
    """
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def get_motion_score(self, frame1, frame2):
        """Calculate absolute difference between two frames."""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Resize for faster processing
        gray1 = cv2.resize(gray1, (320, 180))
        gray2 = cv2.resize(gray2, (320, 180))
        
        diff = cv2.absdiff(gray1, gray2)
        score = np.mean(diff)
        return score

    def analyze_video(self, video_path: str, interval_sec: float = 1.0):
        """
        Scans video and returns a list of action scores per second.
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        
        scores = []
        
        for t in np.arange(0, duration, interval_sec):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ret1, frame1 = cap.read()
            if not ret1: break
            
            cap.set(cv2.CAP_PROP_POS_MSEC, (t + 0.5) * 1000) # Check 0.5s later
            ret2, frame2 = cap.read()
            if not ret2: break
            
            score = self.get_motion_score(frame1, frame2)
            scores.append({"time": t, "score": score})
            
        cap.release()
        return scores

    def get_sampling_plan(self, video_path: str, base_fps: float = 2.0):
        """
        Generates a plan for which frames to extract based on motion.
        """
        scores = self.analyze_video(video_path)
        plan = []
        
        for entry in scores:
            score = entry["score"]
            t = entry["time"]
            
            if score > 5.0: # High action
                sampling = base_fps
                category = "high_action"
            elif score > 1.0: # Moderate
                sampling = base_fps / 2
                category = "moderate"
            elif score > 0.2: # Low
                sampling = 0.2 # 1 frame every 5 seconds
                category = "low_action"
            else:
                sampling = 0
                category = "static"
                
            plan.append({
                "start": t,
                "end": t + 1.0,
                "fps": sampling,
                "category": category
            })
            
        return plan
