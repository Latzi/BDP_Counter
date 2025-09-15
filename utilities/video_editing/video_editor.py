import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import os
import threading
import shutil
import time
import json
from pathlib import Path
from tkinterdnd2 import DND_FILES, TkinterDnD


class VideoProcessor:
    def __init__(self, root):
        self.root = root
        self.root.title("🎬 Video Processor Pro")
        self.root.geometry("800x650")
        self.root.minsize(600, 500)

        # Initialize variables
        self.current_video_path = None
        self.output_dir = None
        self.is_processing = False
        self.current_operation = None
        self.start_time = None
        self.recent_files = []
        self.preferences = self.load_preferences()

        # Configure style
        self.setup_styles()
        self.setup_ui()

        # Handle window closing and drag-drop
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.setup_drag_drop()

        # Load recent files
        self.load_recent_files()

    def setup_styles(self):
        """Configure modern styling"""
        style = ttk.Style()

        # Configure colors and fonts
        self.colors = {
            'primary': '#2196F3',
            'success': '#4CAF50',
            'warning': '#FF9800',
            'error': '#F44336',
            'surface': '#F5F5F5',
            'text': '#212121',
            'text_secondary': '#757575'
        }

        # Configure ttk styles
        style.configure('Title.TLabel', font=('Arial', 18, 'bold'), foreground=self.colors['primary'])
        style.configure('Subtitle.TLabel', font=('Arial', 10, 'bold'), foreground=self.colors['text'])
        style.configure('Info.TLabel', font=('Arial', 9), foreground=self.colors['text_secondary'])
        style.configure('Primary.TButton', font=('Arial', 10, 'bold'))
        style.configure('Success.TLabel', foreground=self.colors['success'], font=('Arial', 10, 'bold'))
        style.configure('Warning.TLabel', foreground=self.colors['warning'], font=('Arial', 10, 'bold'))
        style.configure('Error.TLabel', foreground=self.colors['error'], font=('Arial', 10, 'bold'))

    def setup_ui(self):
        # Create main container with scrolling capability
        main_canvas = tk.Canvas(self.root, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=main_canvas.yview)
        scrollable_frame = ttk.Frame(main_canvas)

        # Configure scrolling
        scrollable_frame.bind(
            "<Configure>",
            lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all"))
        )

        main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        main_canvas.configure(yscrollcommand=scrollbar.set)

        # Pack canvas and scrollbar
        main_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Create main container with padding inside scrollable frame
        main_container = ttk.Frame(scrollable_frame)
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Enable mouse wheel scrolling
        def _on_mousewheel(event):
            main_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_to_mousewheel(event):
            main_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        def _unbind_from_mousewheel(event):
            main_canvas.unbind_all("<MouseWheel>")

        main_canvas.bind('<Enter>', _bind_to_mousewheel)
        main_canvas.bind('<Leave>', _unbind_from_mousewheel)

        # Store references
        self.main_canvas = main_canvas
        self.scrollable_frame = scrollable_frame

        # Create all sections
        self.create_header(main_container)
        self.create_file_section(main_container)
        self.create_info_section(main_container)
        self.create_operations_section(main_container)
        self.create_progress_section(main_container)
        self.create_status_section(main_container)

    def create_header(self, parent):
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill=tk.X, pady=(0, 20))

        # Title and subtitle
        title_label = ttk.Label(header_frame, text="🎬 Video Processor Pro", style='Title.TLabel')
        title_label.pack(anchor=tk.W)

        subtitle_label = ttk.Label(header_frame, text="Professional video rotation and format conversion",
                                   style='Info.TLabel')
        subtitle_label.pack(anchor=tk.W, pady=(5, 0))

    def create_file_section(self, parent):
        # File selection section with compact design for small screens
        file_frame = ttk.LabelFrame(parent, text=" 📁 Video Selection ", padding=12)
        file_frame.pack(fill=tk.X, pady=(0, 12))

        # Create compact drag-drop area
        self.drop_frame = tk.Frame(file_frame, height=70, bg='#F8F9FA', relief=tk.RAISED, borderwidth=2)
        self.drop_frame.pack(fill=tk.X, pady=(0, 12))
        self.drop_frame.pack_propagate(False)

        # Drag-drop label
        drop_label = tk.Label(self.drop_frame,
                              text="📎 Drag & Drop Video Here or use Select button",
                              bg='#F8F9FA',
                              font=('Arial', 10),
                              fg=self.colors['text_secondary'])
        drop_label.pack(expand=True)

        # File selection buttons in horizontal layout
        button_frame = ttk.Frame(file_frame)
        button_frame.pack(fill=tk.X)

        self.select_video_btn = ttk.Button(button_frame, text="📂 Select Video",
                                           command=self.select_video, style='Primary.TButton')
        self.select_video_btn.pack(side=tk.LEFT, padx=(0, 8))

        # Recent files button
        self.recent_btn = ttk.Button(button_frame, text="🕒 Recent",
                                     command=self.show_recent_files)
        self.recent_btn.pack(side=tk.LEFT, padx=(0, 8))

        # Output directory button
        self.select_output_btn = ttk.Button(button_frame, text="📁 Output",
                                            command=self.select_output_dir)
        self.select_output_btn.pack(side=tk.LEFT)

        # Current file info - more compact
        self.file_info_frame = ttk.Frame(file_frame)
        self.file_info_frame.pack(fill=tk.X, pady=(12, 0))

        self.video_label = ttk.Label(self.file_info_frame, text="No video selected", style='Info.TLabel')
        self.video_label.pack(anchor=tk.W)

        self.output_label = ttk.Label(self.file_info_frame, text="Output: Same as input file", style='Info.TLabel')
        self.output_label.pack(anchor=tk.W, pady=(2, 0))

    def create_info_section(self, parent):
        # Video information with compact display
        info_frame = ttk.LabelFrame(parent, text=" 📊 Video Information ", padding=12)
        info_frame.pack(fill=tk.X, pady=(0, 12))

        # Create info display with compact grid
        self.info_grid = ttk.Frame(info_frame)
        self.info_grid.pack(fill=tk.X)

        # Info labels (will be populated when video is selected)
        self.info_labels = {}
        self.create_info_grid()

    def create_info_grid(self):
        # Clear existing labels
        for widget in self.info_grid.winfo_children():
            widget.destroy()

        if not self.current_video_path:
            no_video_label = ttk.Label(self.info_grid,
                                       text="📹 Select a video file to view information",
                                       style='Info.TLabel')
            no_video_label.pack(expand=True)
            return

        # Create compact grid layout for video info
        info_data = [
            ("📄 File:", "filename"),
            ("📐 Resolution:", "resolution"),
            ("🎯 FPS:", "fps"),
            ("⏱️ Duration:", "duration"),
            ("📊 Frames:", "frames"),
            ("💾 Size:", "size"),
            ("🎞️ Format:", "format")
        ]

        for i, (label, key) in enumerate(info_data):
            row = i // 2
            col = (i % 2) * 2

            ttk.Label(self.info_grid, text=label, style='Subtitle.TLabel').grid(
                row=row, column=col, sticky=tk.W, padx=(0, 8), pady=3)

            self.info_labels[key] = ttk.Label(self.info_grid, text="", style='Info.TLabel')
            self.info_labels[key].grid(row=row, column=col + 1, sticky=tk.W, padx=(0, 15), pady=3)

    def create_operations_section(self, parent):
        # Operations with compact organization
        ops_frame = ttk.LabelFrame(parent, text=" ⚙️ Operations ", padding=12)
        ops_frame.pack(fill=tk.X, pady=(0, 12))

        # Rotation section - more compact
        rotation_frame = ttk.Frame(ops_frame)
        rotation_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(rotation_frame, text="🔄 Rotation", style='Subtitle.TLabel').pack(side=tk.LEFT, padx=(0, 15))

        self.rotate_cw_btn = ttk.Button(rotation_frame, text="↻ Clockwise",
                                        command=self.rotate_clockwise, style='Primary.TButton')
        self.rotate_cw_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.rotate_ccw_btn = ttk.Button(rotation_frame, text="↺ Counter-CW",
                                         command=self.rotate_counterclockwise, style='Primary.TButton')
        self.rotate_ccw_btn.pack(side=tk.LEFT)

        # Separator
        ttk.Separator(ops_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        # Format conversion section - more compact
        format_frame = ttk.Frame(ops_frame)
        format_frame.pack(fill=tk.X)

        ttk.Label(format_frame, text="🔄 Convert", style='Subtitle.TLabel').pack(side=tk.LEFT, padx=(0, 15))

        ttk.Label(format_frame, text="to:", style='Info.TLabel').pack(side=tk.LEFT, padx=(0, 5))

        self.format_var = tk.StringVar(value="mp4")
        self.format_combo = ttk.Combobox(format_frame, textvariable=self.format_var,
                                         values=["mp4", "avi", "mov", "mkv", "flv", "wmv"],
                                         state="readonly", width=8)
        self.format_combo.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(format_frame, text="Quality:", style='Info.TLabel').pack(side=tk.LEFT, padx=(0, 5))

        self.quality_var = tk.StringVar(value="high")
        quality_combo = ttk.Combobox(format_frame, textvariable=self.quality_var,
                                     values=["high", "medium", "low"], state="readonly", width=8)
        quality_combo.pack(side=tk.LEFT, padx=(0, 8))

        self.convert_btn = ttk.Button(format_frame, text="🔄 Convert",
                                      command=self.convert_format, style='Primary.TButton')
        self.convert_btn.pack(side=tk.LEFT)

    def create_progress_section(self, parent):
        # Compact progress section
        progress_frame = ttk.LabelFrame(parent, text=" 📈 Progress ", padding=12)
        progress_frame.pack(fill=tk.X, pady=(0, 12))

        # Progress bar with percentage in one line
        progress_container = ttk.Frame(progress_frame)
        progress_container.pack(fill=tk.X, pady=(0, 8))

        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_container, variable=self.progress_var,
                                            maximum=100, length=300)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        self.progress_percent_label = ttk.Label(progress_container, text="0%", style='Info.TLabel', width=6)
        self.progress_percent_label.pack(side=tk.RIGHT)

        # Compact status and ETA in one line
        details_frame = ttk.Frame(progress_frame)
        details_frame.pack(fill=tk.X)

        self.processing_label = ttk.Label(details_frame, text="", style='Warning.TLabel')
        self.processing_label.pack(side=tk.LEFT)

        self.eta_label = ttk.Label(details_frame, text="", style='Info.TLabel')
        self.eta_label.pack(side=tk.RIGHT)

        # Cancel button (hidden by default) - more compact
        self.cancel_btn = ttk.Button(progress_frame, text="❌ Cancel",
                                     command=self.cancel_operation)
        # Pack when needed

    def create_status_section(self, parent):
        # Compact status section
        status_frame = ttk.Frame(parent)
        status_frame.pack(fill=tk.X)

        self.status_label = ttk.Label(status_frame, text="🟢 Ready to process videos", style='Success.TLabel')
        self.status_label.pack(anchor=tk.W)

        # Disk space warning - more compact
        self.disk_space_label = ttk.Label(status_frame, text="", style='Info.TLabel')
        self.disk_space_label.pack(anchor=tk.W, pady=(2, 0))

        self.update_disk_space_info()

    def setup_drag_drop(self):
        """Setup drag and drop functionality"""
        try:
            self.drop_frame.drop_target_register(DND_FILES)
            self.drop_frame.dnd_bind('<<Drop>>', self.on_file_drop)
        except:
            # Fallback if tkinterdnd2 not available
            pass

    def on_file_drop(self, event):
        """Handle dropped files"""
        files = self.root.tk.splitlist(event.data)
        if files:
            file_path = files[0]
            if self.validate_video_file(file_path):
                self.load_video(file_path)
            else:
                messagebox.showerror("Invalid File",
                                     "Please drop a valid video file.\n\n"
                                     "Supported formats: MP4, AVI, MOV, MKV, FLV, WMV, M4V, 3GP")

    def validate_video_file(self, file_path):
        """Validate if file is a supported video format"""
        if not os.path.exists(file_path):
            return False

        valid_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.m4v', '.3gp']
        file_ext = os.path.splitext(file_path)[1].lower()

        if file_ext not in valid_extensions:
            return False

        # Additional validation: try to open with OpenCV
        try:
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                return False

            # Check if it has frames
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            return frame_count > 0
        except:
            return False

    def check_disk_space(self, required_space_mb):
        """Check if there's enough disk space"""
        output_dir = self.output_dir if self.output_dir else os.path.dirname(self.current_video_path)

        try:
            _, _, free_bytes = shutil.disk_usage(output_dir)
            free_mb = free_bytes / (1024 * 1024)
            return free_mb > required_space_mb * 1.5  # 50% buffer
        except:
            return True  # Assume OK if can't check

    def update_disk_space_info(self):
        """Update disk space information"""
        if not self.current_video_path:
            self.disk_space_label.config(text="")
            return

        try:
            output_dir = self.output_dir if self.output_dir else os.path.dirname(self.current_video_path)
            _, _, free_bytes = shutil.disk_usage(output_dir)
            free_gb = free_bytes / (1024 * 1024 * 1024)

            if free_gb < 1:
                self.disk_space_label.config(text=f"⚠️ Low disk space: {free_gb:.1f} GB available",
                                             foreground=self.colors['warning'])
            else:
                self.disk_space_label.config(text=f"💾 Available space: {free_gb:.1f} GB",
                                             foreground=self.colors['text_secondary'])
        except:
            self.disk_space_label.config(text="")

    def load_preferences(self):
        """Load user preferences"""
        try:
            prefs_file = os.path.expanduser("~/.video_processor_prefs.json")
            if os.path.exists(prefs_file):
                with open(prefs_file, 'r') as f:
                    return json.load(f)
        except:
            pass
        return {"recent_files": [], "output_dir": "", "quality": "high"}

    def save_preferences(self):
        """Save user preferences"""
        try:
            prefs_file = os.path.expanduser("~/.video_processor_prefs.json")
            prefs = {
                "recent_files": self.recent_files[-10:],  # Keep last 10
                "output_dir": self.output_dir or "",
                "quality": self.quality_var.get()
            }
            with open(prefs_file, 'w') as f:
                json.dump(prefs, f)
        except:
            pass

    def load_recent_files(self):
        """Load recent files from preferences"""
        self.recent_files = self.preferences.get("recent_files", [])
        if self.preferences.get("output_dir"):
            self.output_dir = self.preferences["output_dir"]
            # Truncate long paths for display
            display_path = self.output_dir if len(self.output_dir) < 50 else "..." + self.output_dir[-47:]
            self.output_label.config(text=f"Output: {display_path}")

    def add_to_recent_files(self, file_path):
        """Add file to recent files list"""
        if file_path in self.recent_files:
            self.recent_files.remove(file_path)
        self.recent_files.append(file_path)
        self.save_preferences()

    def show_recent_files(self):
        """Show recent files menu"""
        if not self.recent_files:
            messagebox.showinfo("No Recent Files", "No recent video files found.")
            return

        # Create popup menu
        popup = tk.Toplevel(self.root)
        popup.title("Recent Files")
        popup.geometry("500x300")
        popup.transient(self.root)
        popup.grab_set()

        # Center the popup
        popup.geometry("+%d+%d" % (self.root.winfo_rootx() + 50, self.root.winfo_rooty() + 50))

        ttk.Label(popup, text="Recent Video Files", style='Subtitle.TLabel').pack(pady=10)

        # List of recent files
        frame = ttk.Frame(popup)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        listbox = tk.Listbox(frame, font=('Arial', 10))
        scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=listbox.yview)
        listbox.config(yscrollcommand=scrollbar.set)

        for file_path in reversed(self.recent_files):
            if os.path.exists(file_path):
                listbox.insert(0, os.path.basename(file_path))
            else:
                self.recent_files.remove(file_path)

        listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def on_select():
            selection = listbox.curselection()
            if selection:
                file_path = list(reversed([f for f in self.recent_files if os.path.exists(f)]))[selection[0]]
                self.load_video(file_path)
                popup.destroy()

        ttk.Button(popup, text="Select", command=on_select).pack(pady=10)

    def select_video(self):
        """Enhanced video selection with better error handling"""
        if self.is_processing:
            if self.check_if_busy():
                return

        filetypes = [
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.m4v *.3gp"),
            ("MP4 files", "*.mp4"),
            ("AVI files", "*.avi"),
            ("MOV files", "*.mov"),
            ("All files", "*.*")
        ]

        filepath = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=filetypes
        )

        if filepath:
            self.load_video(filepath)

    def load_video(self, filepath):
        """Load video with comprehensive validation"""
        try:
            # Validate file exists and is accessible
            if not os.path.exists(filepath):
                messagebox.showerror("File Not Found", f"The file does not exist:\n{filepath}")
                return

            if not os.access(filepath, os.R_OK):
                messagebox.showerror("Access Denied", f"Cannot read the file. Check permissions:\n{filepath}")
                return

            # Validate it's a video file
            if not self.validate_video_file(filepath):
                messagebox.showerror("Invalid Video File",
                                     f"The selected file is not a valid video file or is corrupted:\n{filepath}\n\n"
                                     "Please select a valid video file in supported formats.")
                return

            # Check file size (warn for very large files)
            file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
            if file_size_mb > 1000:  # 1GB
                response = messagebox.askyesno("Large File Warning",
                                               f"This is a large video file ({file_size_mb:.1f} MB).\n\n"
                                               "Processing may take a very long time and use significant memory.\n\n"
                                               "Do you want to continue?")
                if not response:
                    return

            # Load the video
            self.current_video_path = filepath
            filename = os.path.basename(filepath)
            self.video_label.config(text=f"📹 {filename}")

            # Add to recent files
            self.add_to_recent_files(filepath)

            # Load video information
            self.load_video_info()

            # Update disk space info
            self.update_disk_space_info()

            # Update UI state
            self.update_ui_state()

        except Exception as e:
            messagebox.showerror("Error Loading Video", f"Failed to load video file:\n{str(e)}")

    def load_video_info(self):
        """Load and display comprehensive video information"""
        if not self.current_video_path:
            return

        try:
            self.create_info_grid()  # Recreate the grid

            cap = cv2.VideoCapture(self.current_video_path)

            if not cap.isOpened():
                raise Exception("Could not open video file")

            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0

            # Get file info
            file_size = os.path.getsize(self.current_video_path) / (1024 * 1024)
            file_format = os.path.splitext(self.current_video_path)[1][1:].upper()

            # Update labels
            self.info_labels["filename"].config(text=os.path.basename(self.current_video_path))
            self.info_labels["resolution"].config(text=f"{width} × {height}")
            self.info_labels["fps"].config(text=f"{fps:.2f} FPS")
            self.info_labels["duration"].config(
                text=f"{duration:.2f} seconds ({duration // 60:.0f}m {duration % 60:.0f}s)")
            self.info_labels["frames"].config(text=f"{frame_count:,}")
            self.info_labels["size"].config(text=f"{file_size:.2f} MB")
            self.info_labels["format"].config(text=file_format)

            cap.release()

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load video info: {str(e)}")
            # Clear video selection on error
            self.current_video_path = None
            self.video_label.config(text="No video selected")
            self.create_info_grid()

    def update_ui_state(self):
        """Update UI based on current state"""
        has_video = bool(self.current_video_path)
        state = "normal" if has_video and not self.is_processing else "disabled"

        # Update operation buttons
        self.rotate_cw_btn.config(state=state)
        self.rotate_ccw_btn.config(state=state)
        self.convert_btn.config(state=state)
        self.format_combo.config(state="readonly" if has_video and not self.is_processing else "disabled")

    def select_output_dir(self):
        """Select output directory"""
        if self.is_processing:
            return

        directory = filedialog.askdirectory(title="Select Output Directory")
        if directory:
            self.output_dir = directory
            # Truncate long paths for display
            display_path = directory if len(directory) < 50 else "..." + directory[-47:]
            self.output_label.config(text=f"Output: {display_path}")
            self.save_preferences()
            self.update_disk_space_info()

    def get_output_path(self, suffix="", extension=None):
        """Generate output path with better naming"""
        if not self.current_video_path:
            return None

        base_dir = self.output_dir if self.output_dir else os.path.dirname(self.current_video_path)
        filename = Path(self.current_video_path).stem
        original_ext = Path(self.current_video_path).suffix
        new_ext = extension if extension else original_ext

        # Add timestamp if file exists
        output_filename = f"{filename}{suffix}{new_ext}"
        output_path = os.path.join(base_dir, output_filename)

        counter = 1
        while os.path.exists(output_path):
            output_filename = f"{filename}{suffix}_{counter}{new_ext}"
            output_path = os.path.join(base_dir, output_filename)
            counter += 1

        return output_path

    def estimate_output_size(self, operation_type):
        """Estimate output file size"""
        if not self.current_video_path:
            return 0

        current_size_mb = os.path.getsize(self.current_video_path) / (1024 * 1024)

        if operation_type == "rotation":
            return current_size_mb * 1.05  # Slight increase due to re-encoding
        elif operation_type == "conversion":
            quality_factor = {"high": 1.0, "medium": 0.7, "low": 0.5}
            return current_size_mb * quality_factor.get(self.quality_var.get(), 1.0)

        return current_size_mb

    def show_confirmation(self, operation_type, output_path, additional_info=""):
        """Enhanced confirmation dialog"""
        if not self.check_output_directory(output_path):
            return False

        if not self.check_file_exists(output_path):
            return False

        input_file = os.path.basename(self.current_video_path)
        output_file = os.path.basename(output_path)
        output_dir = os.path.dirname(output_path)

        # Get file sizes and estimates
        input_size_mb = os.path.getsize(self.current_video_path) / (1024 * 1024)
        estimated_output_mb = self.estimate_output_size(operation_type.lower())

        # Check disk space
        if not self.check_disk_space(estimated_output_mb):
            messagebox.showerror("Insufficient Disk Space",
                                 f"Not enough disk space for this operation.\n\n"
                                 f"Required: ~{estimated_output_mb:.1f} MB\n"
                                 f"Please free up disk space or choose a different output location.")
            return False

        # Get time estimation
        try:
            cap = cv2.VideoCapture(self.current_video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration_seconds = frame_count / fps if fps > 0 else 0
            cap.release()

            # More accurate time estimation based on operation
            if "rotation" in operation_type.lower():
                estimated_time = duration_seconds * 2  # Rotation is faster
            else:
                estimated_time = duration_seconds * 4  # Conversion takes longer

            if estimated_time > 60:
                time_estimate = f"\n⏱️ Estimated Time: {estimated_time / 60:.1f} minutes"
            else:
                time_estimate = f"\n⏱️ Estimated Time: {estimated_time:.0f} seconds"
        except:
            time_estimate = ""

        message = f"""🎬 {operation_type}

📥 Input: {input_file}
📤 Output: {output_file}
📁 Location: {output_dir}

📊 Input Size: {input_size_mb:.1f} MB
📈 Estimated Output: {estimated_output_mb:.1f} MB
{additional_info}{time_estimate}

✅ Proceed with this operation?

💡 Tip: You can continue using other applications while processing."""

        return messagebox.askyesno("Confirm Operation", message, icon='question')

    def check_output_directory(self, output_path):
        """Enhanced directory checking"""
        output_dir = os.path.dirname(output_path)

        try:
            if not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)

            if not os.access(output_dir, os.W_OK):
                messagebox.showerror("Permission Error",
                                     f"No write permission for directory:\n{output_dir}\n\n"
                                     "Please choose a different output location or check folder permissions.")
                return False

            return True
        except Exception as e:
            messagebox.showerror("Directory Error", f"Cannot access output directory:\n{str(e)}")
            return False

    def check_file_exists(self, output_path):
        """Check if output file exists"""
        if os.path.exists(output_path):
            return messagebox.askyesno(
                "File Exists",
                f"📄 The file '{os.path.basename(output_path)}' already exists.\n\n"
                "Do you want to overwrite it?"
            )
        return True

    def set_processing_state(self, is_processing, operation_name=""):
        """Enhanced processing state management"""
        self.is_processing = is_processing
        self.current_operation = operation_name if is_processing else None

        if is_processing:
            self.start_time = time.time()

        # Update UI controls
        self.update_ui_state()

        # Update visual indicators
        if is_processing:
            self.processing_label.config(text=f"🔄 {operation_name}...")
            self.progress_var.set(0)
            self.progress_percent_label.config(text="0%")
            self.root.title(f"🎬 Video Processor Pro - {operation_name}")

            # Show cancel button with compact spacing
            self.cancel_btn.pack(pady=(8, 0))
        else:
            self.processing_label.config(text="")
            self.progress_var.set(0)
            self.progress_percent_label.config(text="")
            self.eta_label.config(text="")
            self.root.title("🎬 Video Processor Pro")

            # Hide cancel button
            self.cancel_btn.pack_forget()

    def update_progress(self, current_frame, total_frames):
        """Update progress with ETA calculation"""
        if total_frames <= 0:
            return

        progress = (current_frame / total_frames) * 100
        self.progress_var.set(progress)
        self.progress_percent_label.config(text=f"{progress:.1f}%")

        # Calculate ETA
        if self.start_time and current_frame > 0:
            elapsed = time.time() - self.start_time
            fps_processing = current_frame / elapsed
            remaining_frames = total_frames - current_frame
            eta_seconds = remaining_frames / fps_processing if fps_processing > 0 else 0

            if eta_seconds > 60:
                eta_text = f"⏱️ ETA: {eta_seconds / 60:.1f} min"
            else:
                eta_text = f"⏱️ ETA: {eta_seconds:.0f} sec"

            self.eta_label.config(text=eta_text)

    def cancel_operation(self):
        """Cancel current operation"""
        response = messagebox.askyesno(
            "Cancel Operation",
            f"Are you sure you want to cancel the current {self.current_operation}?\n\n"
            "⚠️ The output file may be incomplete or corrupted.",
            icon='warning'
        )

        if response:
            # This is a simplified cancellation - in a real implementation,
            # you'd need to properly stop the processing thread
            self.set_processing_state(False)
            self.status_label.config(text="❌ Operation cancelled by user", style='Error.TLabel')

    def check_if_busy(self):
        """Enhanced busy check with better messaging"""
        if self.is_processing:
            messagebox.showwarning(
                "🔄 Operation in Progress",
                f"Currently processing: {self.current_operation}\n\n"
                "⏳ Please wait for the current operation to complete\n"
                "before starting a new one.\n\n"
                "💡 You can see the progress below or cancel if needed."
            )
            return True
        return False

    def rotate_video(self, clockwise=True):
        """Enhanced video rotation with better error handling"""
        if not self.current_video_path:
            messagebox.showwarning("No Video Selected", "📹 Please select a video file first")
            return

        if self.check_if_busy():
            return

        direction = "clockwise" if clockwise else "counter-clockwise"
        suffix = "_rotated_cw" if clockwise else "_rotated_ccw"
        output_path = self.get_output_path(suffix)

        if not output_path:
            return

        # Show confirmation
        operation_name = f"Rotate Video {direction.title()} 90°"
        additional_info = f"\n🔄 Direction: {direction.title()}\n📐 Dimensions will be swapped (W↔H)"

        if not self.show_confirmation(operation_name, output_path, additional_info):
            return

        def process():
            cap = None
            out = None
            try:
                self.set_processing_state(True, f"Rotating {direction}")
                self.status_label.config(text=f"🔄 Rotating video {direction}...", style='Warning.TLabel')

                cap = cv2.VideoCapture(self.current_video_path)

                if not cap.isOpened():
                    raise Exception("Could not open video file")

                # Get properties
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                if total_frames <= 0:
                    raise Exception("Video has no frames")

                # Create output video
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, fps, (height, width))

                if not out.isOpened():
                    raise Exception("Could not create output video file")

                frame_count = 0

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    # Rotate frame
                    if clockwise:
                        rotated_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                    else:
                        rotated_frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

                    out.write(rotated_frame)
                    frame_count += 1

                    # Update progress
                    self.update_progress(frame_count, total_frames)

                    # Check for cancellation (simplified)
                    if not self.is_processing:
                        break

                self.progress_var.set(100)
                self.status_label.config(text=f"✅ Video rotated successfully! Saved: {os.path.basename(output_path)}",
                                         style='Success.TLabel')

                # Show completion notification
                messagebox.showinfo("✅ Success!",
                                    f"Video rotated {direction} successfully!\n\n"
                                    f"📁 Saved to: {output_path}")

            except Exception as e:
                error_msg = f"❌ Failed to rotate video: {str(e)}"
                self.status_label.config(text=error_msg, style='Error.TLabel')
                messagebox.showerror("❌ Rotation Error",
                                     f"Could not rotate the video:\n\n{str(e)}\n\n"
                                     "💡 Try:\n• Checking if the file is corrupted\n"
                                     "• Ensuring enough disk space\n• Using a different output location")
            finally:
                if cap:
                    cap.release()
                if out:
                    out.release()
                self.set_processing_state(False)

        # Run in thread
        thread = threading.Thread(target=process, daemon=True)
        thread.start()

    def rotate_clockwise(self):
        self.rotate_video(clockwise=True)

    def rotate_counterclockwise(self):
        self.rotate_video(clockwise=False)

    def convert_format(self):
        """Enhanced format conversion"""
        if not self.current_video_path:
            messagebox.showwarning("No Video Selected", "📹 Please select a video file first")
            return

        if self.check_if_busy():
            return

        target_format = self.format_var.get()
        current_format = os.path.splitext(self.current_video_path)[1][1:].lower()

        if target_format.lower() == current_format:
            messagebox.showinfo("Same Format", f"📄 The video is already in {target_format.upper()} format!")
            return

        output_path = self.get_output_path(f"_converted", f".{target_format}")

        if not output_path:
            return

        # Show confirmation
        operation_name = f"Convert to {target_format.upper()}"
        quality = self.quality_var.get()
        additional_info = f"\n🔄 {current_format.upper()} → {target_format.upper()}\n⚡ Quality: {quality.title()}"

        if not self.show_confirmation(operation_name, output_path, additional_info):
            return

        def process():
            cap = None
            out = None
            try:
                self.set_processing_state(True, f"Converting to {target_format.upper()}")
                self.status_label.config(text=f"🔄 Converting to {target_format.upper()}...", style='Warning.TLabel')

                cap = cv2.VideoCapture(self.current_video_path)

                if not cap.isOpened():
                    raise Exception("Could not open video file")

                # Get properties
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                if total_frames <= 0:
                    raise Exception("Video has no frames")

                # Choose codec based on format and quality
                codec_map = {
                    'mp4': 'mp4v',
                    'avi': 'XVID',
                    'mov': 'mp4v',
                    'mkv': 'XVID',
                    'flv': 'FLV1',
                    'wmv': 'WMV2'
                }

                codec = codec_map.get(target_format, 'mp4v')
                fourcc = cv2.VideoWriter_fourcc(*codec)

                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

                if not out.isOpened():
                    raise Exception(f"Could not create output video file with {codec} codec")

                frame_count = 0

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    # Apply quality settings (simplified)
                    if quality == "low":
                        frame = cv2.resize(frame, (width // 2, height // 2))
                        frame = cv2.resize(frame, (width, height))
                    elif quality == "medium":
                        frame = cv2.bilateralFilter(frame, 5, 50, 50)

                    out.write(frame)
                    frame_count += 1

                    # Update progress
                    self.update_progress(frame_count, total_frames)

                    # Check for cancellation
                    if not self.is_processing:
                        break

                self.progress_var.set(100)
                self.status_label.config(text=f"✅ Video converted successfully! Saved: {os.path.basename(output_path)}",
                                         style='Success.TLabel')

                # Show completion notification
                messagebox.showinfo("✅ Success!",
                                    f"Video converted to {target_format.upper()} successfully!\n\n"
                                    f"📁 Saved to: {output_path}")

            except Exception as e:
                error_msg = f"❌ Failed to convert video: {str(e)}"
                self.status_label.config(text=error_msg, style='Error.TLabel')
                messagebox.showerror("❌ Conversion Error",
                                     f"Could not convert the video:\n\n{str(e)}\n\n"
                                     "💡 Try:\n• A different output format\n"
                                     "• Checking codec compatibility\n• Using different quality settings")
            finally:
                if cap:
                    cap.release()
                if out:
                    out.release()
                self.set_processing_state(False)

        # Run in thread
        thread = threading.Thread(target=process, daemon=True)
        thread.start()

    def on_closing(self):
        """Enhanced window closing handler"""
        if self.is_processing:
            response = messagebox.askyesno(
                "🔄 Processing in Progress",
                f"A {self.current_operation} operation is currently running.\n\n"
                "⚠️ Closing now may corrupt the output file.\n\n"
                "Are you sure you want to close the application?",
                icon='warning'
            )
            if not response:
                return

        # Save preferences
        self.save_preferences()
        self.root.destroy()


def main():
    try:
        # Try to use tkinterdnd2 for drag-drop
        root = TkinterDnD.Tk()
    except:
        # Fallback to regular tkinter if tkinterdnd2 not available
        root = tk.Tk()

    app = VideoProcessor(root)

    try:
        root.mainloop()
    except KeyboardInterrupt:
        root.destroy()


if __name__ == "__main__":
    main()