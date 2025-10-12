import tkinter as tk
from tkinter import ttk, scrolledtext
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from datetime import datetime


class GuardGUI:
    def __init__(self, face_guard=None):
        """
        Initialize the Guard GUI with camera feed and log display.

        Args:
            face_guard: FaceGuard instance for camera operations
        """
        self.face_guard = face_guard
        self.root = tk.Tk()
        self.root.title("AI Room Guard System")
        self.root.geometry("1200x700")

        # Configure the root window
        self.root.configure(bg="#2b2b2b")

        # Variables for camera display
        self.camera_label = None
        self.log_text = None
        self.is_running = False
        self.update_thread = None

        # Flags for safe shutdown
        self._gui_destroyed = False
        self._shutdown_lock = threading.Lock()

        # Callback for cleanup on exit
        self._on_exit_callback = None

        # System state tracking for conditional face recognition display
        self.current_state = "IDLE"
        self._state_lock = threading.Lock()

        self.setup_ui()

        # Log buffer for GUI
        self._log_callback = None

    def setup_ui(self):
        """Setup the user interface layout."""
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Configure grid weights
        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)
        main_frame.grid_rowconfigure(0, weight=1)

        # Left side - Camera feed
        self.setup_camera_frame(main_frame)

        # Right side - Logs
        self.setup_log_frame(main_frame)

        # Auto-start monitoring
        self.auto_start_monitoring()

    def setup_camera_frame(self, parent):
        """Setup the camera display frame."""
        camera_frame = ttk.LabelFrame(parent, text="Camera Feed", padding=10)
        camera_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        # Camera display
        self.camera_label = ttk.Label(camera_frame)
        self.camera_label.pack(expand=True, fill=tk.BOTH)

        # Camera status
        self.camera_status = ttk.Label(
            camera_frame, text="Camera: Disconnected", foreground="red"
        )
        self.camera_status.pack(pady=(5, 0))

    def setup_log_frame(self, parent):
        """Setup the log display frame."""
        log_frame = ttk.LabelFrame(parent, text="System Logs", padding=10)
        log_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        # Log text area with scrollbar
        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            wrap=tk.WORD,
            width=50,
            height=30,
            bg="#1e1e1e",
            fg="#ffffff",
            insertbackground="white",
            font=("Consolas", 16),
        )
        self.log_text.pack(expand=True, fill=tk.BOTH)

        # Configure text tags for colored output
        self.log_text.tag_config(
            "info", foreground="#28a745", font=("Consolas", 16)
        )  # Green
        self.log_text.tag_config(
            "error", foreground="#dc3545", font=("Consolas", 16)
        )  # Red
        self.log_text.tag_config(
            "warning", foreground="#ffc107", font=("Consolas", 16)
        )  # Yellow/amber
        self.log_text.tag_config(
            "system", foreground="#17a2b8", font=("Consolas", 16)
        )  # Cyan/teal
        # Clear logs button
        clear_btn = ttk.Button(log_frame, text="Clear Logs", command=self.clear_logs)
        clear_btn.pack(pady=(5, 0))

    def auto_start_monitoring(self):
        """Automatically start monitoring when GUI initializes."""
        if self.face_guard:
            self.is_running = True
            self.camera_status.configure(text="Camera: Active", foreground="green")

            # Start camera update thread
            self.update_thread = threading.Thread(
                target=self.camera_update_loop, daemon=True
            )
            self.update_thread.start()

            self.log_message("Camera monitoring started automatically", "system")

    def log_message(self, message: str, msg_type: str = "info"):
        """
        Add a log message to the display.

        Args:
            message: Message to display
            msg_type: Type of message (info, warning, error, system)
        """
        # Check if GUI is destroyed
        with self._shutdown_lock:
            if self._gui_destroyed:
                return

        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_msg = f"[{timestamp}] {message}\n"

        def update_log():
            try:
                with self._shutdown_lock:
                    if self._gui_destroyed or not self.log_text:
                        return
                    self.log_text.insert(tk.END, formatted_msg, msg_type)
                    self.log_text.see(tk.END)
            except tk.TclError:
                # GUI already destroyed, ignore
                pass

        if threading.current_thread() == threading.main_thread():
            update_log()
        else:
            try:
                self.root.after(0, update_log)
            except (tk.TclError, RuntimeError):
                # GUI destroyed or main thread not in loop
                pass

    def clear_logs(self):
        """Clear all logs from the display."""
        if self.log_text:
            self.log_text.delete(1.0, tk.END)

    def set_system_state(self, state: str):
        """
        Update the current system state.
        Args:
            state: One of "IDLE", "MONITORING", "TRUSTED", "INTRUDER"
        """
        with self._state_lock:
            self.current_state = state
        self.log_message(f"System state changed to: {state}", "system")

    def update_camera_display(self):
        """Update the camera display with current frame and detections."""
        # Check if GUI destroyed
        with self._shutdown_lock:
            if self._gui_destroyed:
                return

        if not self.face_guard:
            return

        # Check if cleanup in progress
        if hasattr(self.face_guard, "_cleanup_in_progress"):
            if self.face_guard._cleanup_in_progress:
                return

        # Use camera lock if available
        if hasattr(self.face_guard, "_camera_lock"):
            with self.face_guard._camera_lock:
                if not self.face_guard.cap or not self.face_guard.cap.isOpened():
                    return
                ret, frame = self.face_guard.cap.read()
        else:
            if not self.face_guard.cap or not self.face_guard.cap.isOpened():
                return
            ret, frame = self.face_guard.cap.read()

        if not ret:
            return

        frame = cv2.flip(frame, 1)

        # Get current state
        with self._state_lock:
            current_state = self.current_state

        # Only perform face recognition if NOT in IDLE state
        if current_state != "IDLE":
            # Get detections and draw bounding boxes
            detections = self.face_guard.who_is_there(frame)

            for det in detections:
                top, right, bottom, left = det["box"]
                color = (0, 0, 255) if det["is_intruder"] else (0, 255, 0)  # BGR

                # Draw rectangle
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

                # Draw label with background
                label = f"{det['name']} ({det['confidence']:.2f})"
                label_size = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )[0]

                # Background rectangle for text
                cv2.rectangle(
                    frame,
                    (left, bottom - label_size[1] - 10),
                    (left + label_size[0], bottom),
                    color,
                    cv2.FILLED,
                )

                # Text
                cv2.putText(
                    frame,
                    label,
                    (left, bottom - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

        # Convert BGR to RGB for tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize frame to fit in GUI
        height, width = frame_rgb.shape[:2]
        max_width, max_height = 600, 450

        if width > max_width or height > max_height:
            scale = min(max_width / width, max_height / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            frame_rgb = cv2.resize(frame_rgb, (new_width, new_height))

        # Convert to PIL Image and then to PhotoImage
        pil_image = Image.fromarray(frame_rgb)

        try:
            photo = ImageTk.PhotoImage(pil_image)
        except (tk.TclError, RuntimeError):
            # GUI already destroyed
            return

        # Update the label
        def update_gui():
            try:
                with self._shutdown_lock:
                    if self._gui_destroyed or not self.camera_label:
                        return
                    self.camera_label.configure(image=photo)
                    self.camera_label.image = photo  # Keep a reference
            except (tk.TclError, RuntimeError):
                # GUI destroyed
                pass

        if threading.current_thread() == threading.main_thread():
            update_gui()
        else:
            try:
                self.root.after(0, update_gui)
            except (tk.TclError, RuntimeError):
                # GUI destroyed or main thread not in loop
                pass

    def camera_update_loop(self):
        """Main loop for updating camera display."""
        while self.is_running:
            try:
                # Check if GUI destroyed
                with self._shutdown_lock:
                    if self._gui_destroyed:
                        break

                if not self.face_guard:
                    time.sleep(0.1)
                    continue

                # Check if cleanup is in progress
                if hasattr(self.face_guard, "_cleanup_in_progress"):
                    if self.face_guard._cleanup_in_progress:
                        break

                self.update_camera_display()
                time.sleep(0.033)  # ~30 FPS
            except (tk.TclError, RuntimeError):
                # GUI destroyed, exit loop
                break
            except Exception as e:
                # Only log if GUI not destroyed
                with self._shutdown_lock:
                    if not self._gui_destroyed:
                        try:
                            self.log_message(f"Camera update error: {str(e)}", "error")
                        except Exception:
                            pass
                time.sleep(0.1)

        # Log only if GUI still alive
        with self._shutdown_lock:
            if not self._gui_destroyed:
                try:
                    self.log_message("Camera update loop stopped", "system")
                except Exception:
                    pass

    def stop_monitoring(self):
        """Stop the monitoring system."""
        self.is_running = False
        self.camera_status.configure(text="Camera: Disconnected", foreground="red")

        if self.update_thread and self.update_thread.is_alive():
            self.log_message("Waiting for camera thread...", "system")
            self.update_thread.join(timeout=2.0)
            if self.update_thread.is_alive():
                self.log_message("Camera thread did not stop in time", "warning")

        self.log_message("Monitoring system stopped", "system")

    def set_log_callback(self, callback):
        """Set callback function for logging from other modules."""
        self._log_callback = callback

    def set_exit_callback(self, callback):
        """Set callback function to be called when GUI is closed."""
        self._on_exit_callback = callback

    def run(self):
        """Start the GUI main loop."""
        self.log_message("AI Room Guard System initialized", "system")

        # Handle window closing
        def on_closing():
            # Mark GUI as being destroyed
            with self._shutdown_lock:
                self._gui_destroyed = True

            self.log_message("Shutting down system...", "system")
            self.stop_monitoring()

            # Small delay to let threads exit
            time.sleep(0.1)

            # Call the exit callback if set (to notify main system)
            if self._on_exit_callback:
                try:
                    self._on_exit_callback()
                except Exception as e:
                    print(f"Error in exit callback: {e}")

            # Clean up face guard
            if self.face_guard:
                try:
                    self.face_guard.cleanup()
                except Exception as e:
                    print(f"Error cleaning up face guard: {e}")

            # Destroy the window
            try:
                self.root.quit()
                self.root.destroy()
            except Exception as e:
                print(f"Error destroying GUI: {e}")

        self.root.protocol("WM_DELETE_WINDOW", on_closing)

        try:
            self.root.mainloop()
        except Exception as e:
            print(f"GUI mainloop error: {e}")
        finally:
            # Ensure flag is set
            with self._shutdown_lock:
                self._gui_destroyed = True
            
            # Ensure window is destroyed
            try:
                if self.root.winfo_exists():
                    self.root.quit()
                    self.root.destroy()
            except Exception:
                pass


# Global GUI instance for sprint function
_gui_instance = None


def set_gui_instance(gui):
    """Set the global GUI instance for sprint function."""
    global _gui_instance
    _gui_instance = gui


def get_gui_instance():
    """Get the global GUI instance."""
    return _gui_instance
