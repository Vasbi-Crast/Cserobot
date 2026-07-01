"""GUI module for the drawing attribution application.

This module provides a multi-window interface for selecting folders with scanned 
engineering drawings, monitoring the renaming process, and viewing results.

The application uses a frame-based architecture where SampleApp acts as the 
root window manager, switching between different child frames (MainWin, 
ReferenceWin, ProgressBarWin, ResWin) as needed.

Windows:
    MainWin: Folder selection and process initiation.
    ReferenceWin: User help and troubleshooting guide.
    ProgressBarWin: Real-time progress indication with text status.
    ResWin: Completion screen with warning file access.
"""

import os
import tkinter as tk
from threading import Thread
from tkinter import filedialog, font as tkfont, messagebox
from typing import Optional

import customtkinter

from OS_part import start_BE


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
# Current file is in src/, so BASE_DIR is one level up (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

ICON_PATH = os.path.join(ASSETS_DIR, "icons", "icons.ico")
HELP_FILE_PATH = os.path.join(ASSETS_DIR, "texts", "help_text.txt")


# ---------------------------------------------------------------------------
# Theme constants
# ---------------------------------------------------------------------------
BG_COLOR = "#252526"
FG_COLOR = "#363639"
HOVER_COLOR = "#225376"
TEXT_COLOR = "#FFFFFF"
FONT_FAMILY = "LTSuperior-Medium"
FONT_FAMILY_BOLD = "LTSuperior-Bold"


def load_help_text() -> str:
    """Load help text from external file.
    
    Reads the help text from HELP_FILE_PATH. This approach allows
    updating help content without modifying the source code.
    
    Returns:
        str: Help text content. Returns empty string if file not found.
    """
    if os.path.exists(HELP_FILE_PATH):
        try:
            with open(HELP_FILE_PATH, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            print(f"Warning: Could not load help text: {e}")
    return ""


def __init__() -> None:
    """Launch the GUI application.
    
    Creates a SampleApp instance and starts the main event loop.
    """
    app = SampleApp()
    app.mainloop()


class SampleApp(tk.Tk):
    """Root application window managing child frames and shared state.
    
    Attributes:
        PrBar: Progress bar widget shared with ProgressBarWin.
        status_label: Label widget for displaying current processing status.
        fl_stop_proc: Flag to signal process cancellation.
        warnings: Path to the warnings text file generated during processing.
        current_page: Name of the currently displayed frame.
    """

    PrBar: Optional[customtkinter.CTkProgressBar] = None
    status_label: Optional[customtkinter.CTkLabel] = None
    fl_stop_proc: bool = False
    warnings: str = ""
    current_page: str = ""

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the root window and register all child frames."""
        super().__init__(*args, **kwargs)

        container = tk.Frame(self)
        container.pack(side="top", fill="both", expand=True)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        self.title("Cserobot")
        self.iconbitmap(ICON_PATH)
        self.resizable(width=False, height=False)

        self.frames: dict[str, tk.Frame] = {}
        for frame_class in (MainWin, ReferenceWin, ProgressBarWin, ResWin):
            page_name = frame_class.__name__
            frame = frame_class(parent=container, controller=self)
            self.frames[page_name] = frame
            frame.grid(row=0, column=0, sticky="nsew")

        self.show_frame("MainWin")
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

    def show_frame(self, page_name: str) -> None:
        """Raise the specified frame to the front.
        
        Args:
            page_name: Name of the frame class to display.
        """
        self.current_page = page_name
        self.frames[page_name].tkraise()

    def update_status(self, text: str) -> None:
        """Thread-safe method to update the progress status label.
        
        Uses self.after() to schedule the UI update on the main Tkinter thread,
        preventing crashes when called from background processing threads.
        Uses default argument in lambda to capture the text value at call time.
        
        Args:
            text: The status text to display (e.g., "Processing: 5/20 (25%)").
        """
        if self.status_label is not None:
            # IMPORTANT: lambda t=text captures the value, not the reference
            self.after(0, lambda t=text: self.status_label.configure(text=t))

    def _on_closing(self) -> None:
        """Handle window close event with context-aware behavior."""
        if self.current_page == "ProgressBarWin" and not self.fl_stop_proc:
            if messagebox.askokcancel("Quit", "Процесс обработки еще идет. Остановить и выйти?"):
                self.fl_stop_proc = True
                self.destroy()
        else:
            self.destroy()


class MainWin(tk.Frame):
    """Main menu window for folder selection and process start."""

    def __init__(self, parent: tk.Frame, controller: SampleApp) -> None:
        """Initialize the main menu UI elements."""
        super().__init__(parent)
        self.controller = controller
        self.configure(background=BG_COLOR, width=1000, height=450)

        default_font = customtkinter.CTkFont(FONT_FAMILY, 15)
        label_font = tkfont.Font(family=FONT_FAMILY, size=48, weight=tkfont.NORMAL)
        button_font = customtkinter.CTkFont(FONT_FAMILY, 16)
        browse_font = customtkinter.CTkFont(FONT_FAMILY, 14)

        tk.Label(
            self, text="Ксеробот", font=label_font,
            fg=TEXT_COLOR, bg=BG_COLOR,
        ).place(relx=0.5, rely=0.15, anchor="center")

        tk.Label(
            self, text="Путь до ксерокопии(-ий)\nчертежа(-ей)",
            font=default_font, fg=TEXT_COLOR, bg=BG_COLOR, justify="left",
        ).place(relx=0.16, rely=0.44, anchor="center")

        self.dir_entry = customtkinter.CTkEntry(
            self, font=default_font, width=410, height=30,
            text_color=TEXT_COLOR, border_color=FG_COLOR,
        )
        self.dir_entry.insert(0, "C:\\")
        self.dir_entry.place(relx=0.5, rely=0.44, anchor="center")

        customtkinter.CTkButton(
            self, text="Обзор...", width=200, height=40,
            font=browse_font, text_color=TEXT_COLOR,
            fg_color=FG_COLOR, hover_color=HOVER_COLOR,
            command=self._browse_folder,
        ).place(relx=0.85, rely=0.44, anchor="center")

        customtkinter.CTkButton(
            self, text="Начать", width=160, height=50,
            font=button_font, text_color=TEXT_COLOR,
            fg_color=FG_COLOR, hover_color=HOVER_COLOR,
            command=self._start_processing,
        ).place(relx=0.5, rely=0.7, anchor="center")

        customtkinter.CTkButton(
            self, text="Справка", width=130, height=35,
            font=browse_font, text_color=TEXT_COLOR,
            fg_color=FG_COLOR, hover_color=HOVER_COLOR,
            command=lambda: controller.show_frame("ReferenceWin"),
        ).place(relx=0.5, rely=0.85, anchor="center")

    def _browse_folder(self) -> None:
        """Open a folder dialog and populate the path entry."""
        self.dir_entry.delete(0, tk.END)
        path = filedialog.askdirectory(
            initialdir="C:/",
            title="Путь до ксерокопии(-ий) чертежа(-ей)",
        )
        self.dir_entry.insert(0, path)

    def _start_processing(self) -> None:
        """Validate the folder and launch the attribution process."""
        path = self.dir_entry.get()

        if not (os.path.exists(path) and os.access(path, os.F_OK | os.R_OK | os.W_OK)):
            messagebox.showerror(
                title="Ошибка пути",
                message="Введён некорректный путь до каталога\n"
                        "с ксерокопией(-ями) чертежа(-ей)!\n"
                        "Проверьте введёный путь!",
            )
            return

        has_pdf = any(
            f.endswith(".pdf")
            for _, _, files in os.walk(path)
            for f in files
        )

        if not has_pdf:
            messagebox.showerror(
                title="Ошибка файлов",
                message="В указанном каталоге нет ксерокопии(-ий) чертежа(-ей)!\n"
                        "Проверьте указанный каталог и путь до него!",
            )
            return

        Thread(
            target=start_BE, args=[self.controller, path], daemon=True,
        ).start()
        self.controller.show_frame("ProgressBarWin")


class ReferenceWin(tk.Frame):
    """Help window with usage instructions and troubleshooting guide."""

    def __init__(self, parent: tk.Frame, controller: SampleApp) -> None:
        """Initialize the help window UI."""
        super().__init__(parent)
        self.controller = controller
        self.configure(background=BG_COLOR, width=1000, height=450)

        default_font = customtkinter.CTkFont(FONT_FAMILY, 15)
        label_font = tkfont.Font(family=FONT_FAMILY_BOLD, size=48, weight=tkfont.NORMAL)
        button_font = customtkinter.CTkFont(FONT_FAMILY, 16)

        tk.Label(
            self, text="Справка", font=label_font,
            fg=TEXT_COLOR, bg=BG_COLOR,
        ).place(relx=0.5, rely=0.15, anchor="center")

        help_text = load_help_text()
        help_box = customtkinter.CTkTextbox(
            master=self, width=900, corner_radius=0,
            font=default_font, wrap="word",
            fg_color=FG_COLOR, text_color=TEXT_COLOR,
        )
        help_box.insert("end", help_text)
        help_box.configure(state=tk.DISABLED)
        help_box.place(relx=0.5, rely=0.485, anchor="center")

        customtkinter.CTkButton(
            self, text="Назад", width=160, height=50,
            font=button_font, text_color=TEXT_COLOR,
            fg_color=FG_COLOR, hover_color=HOVER_COLOR,
            command=lambda: controller.show_frame("MainWin"),
        ).place(relx=0.5, rely=0.82, anchor="center")


class ProgressBarWin(tk.Frame):
    """Progress indication window with real-time text status."""

    def __init__(self, parent: tk.Frame, controller: SampleApp) -> None:
        """Initialize the progress bar, status label, and stop button."""
        super().__init__(parent)
        self.controller = controller
        self.configure(background=BG_COLOR, width=1000, height=450)

        label_font = tkfont.Font(family=FONT_FAMILY_BOLD, size=48, weight=tkfont.NORMAL)
        button_font = customtkinter.CTkFont(FONT_FAMILY, 16)
        status_font = customtkinter.CTkFont(FONT_FAMILY, 16)

        tk.Label(
            self, text="Обработка...", font=label_font,
            fg=TEXT_COLOR, bg=BG_COLOR,
        ).place(relx=0.5, rely=0.15, anchor="center")

        # Progress bar
        controller.PrBar = customtkinter.CTkProgressBar(
            self, orientation="horizontal", width=800, height=40, corner_radius=20,
        )
        controller.PrBar.set(0)
        controller.PrBar.place(relx=0.5, rely=0.5, anchor="center")

        # Status text label (linked to controller for thread-safe updates)
        controller.status_label = customtkinter.CTkLabel(
            self, text="Подготовка к обработке...",
            font=status_font, fg_color=BG_COLOR, text_color=TEXT_COLOR,
        )
        controller.status_label.place(relx=0.5, rely=0.62, anchor="center")

        # Stop button
        customtkinter.CTkButton(
            self, text="Стоп", width=180, height=60,
            font=button_font, text_color=TEXT_COLOR,
            fg_color=FG_COLOR, hover_color=HOVER_COLOR,
            command=lambda: setattr(controller, "fl_stop_proc", True),
        ).place(relx=0.5, rely=0.82, anchor="center")


class ResWin(tk.Frame):
    """Completion window with access to the warnings log."""

    def __init__(self, parent: tk.Frame, controller: SampleApp) -> None:
        """Initialize the completion screen buttons."""
        super().__init__(parent)
        self.controller = controller
        self.configure(background=BG_COLOR, width=1000, height=450)

        label_font = tkfont.Font(family=FONT_FAMILY, size=48, weight=tkfont.NORMAL)
        button_font = customtkinter.CTkFont(FONT_FAMILY, 20)

        tk.Label(
            self, text="Переименование завершено!",
            font=label_font, fg=TEXT_COLOR, bg=BG_COLOR,
        ).place(relx=0.5, rely=0.15, anchor="center")

        self.warn_btn = customtkinter.CTkButton(
            self, text="Открыть файл\n с предупреждениями",
            width=250, height=80, font=button_font,
            text_color=TEXT_COLOR, fg_color=FG_COLOR, hover_color=HOVER_COLOR,
            command=self._open_warnings,
        )
        self.warn_btn.place(relx=0.5, rely=0.43, anchor="center")

        customtkinter.CTkButton(
            self, text="На главную", width=250, height=80,
            font=button_font, text_color=TEXT_COLOR,
            fg_color=FG_COLOR, hover_color=HOVER_COLOR,
            command=lambda: controller.show_frame("MainWin"),
        ).place(relx=0.5, rely=0.7, anchor="center")

    def _open_warnings(self) -> None:
        """Open the warnings file using the default system application."""
        self.warn_btn.configure(state=tk.DISABLED)
        try:
            if os.path.exists(self.controller.warnings):
                os.startfile(self.controller.warnings)
            else:
                messagebox.showwarning("Файл не найден", "Файл с предупреждениями не найден.")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть файл: {e}")
        finally:
            self.warn_btn.configure(state=tk.NORMAL)