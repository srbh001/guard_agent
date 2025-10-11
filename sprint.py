GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
RESET = "\033[0m"


GIN = f"{GREEN}[INFO]:  {RESET} "
ERR = f"{RED}[ERROR]:   {RESET} "
TST = f"{GREEN}[TEST]:  {RESET} "
WARN = f"{YELLOW}[WARNING]:  {RESET} "

# Global GUI instance for logging
_gui_instance = None

def set_gui_instance(gui):
    """Set the global GUI instance for sprint function."""
    global _gui_instance
    _gui_instance = gui

def sprint(msg, type="i"):
    """
    Print message to console and/or GUI based on availability.
    
    Args:
        msg: Message to display
        type: Message type ("i" for info, "w" for warning, "e" for error)
    """
    # Console output (fallback)
    if type == "w":
        print(WARN, msg)
        gui_type = "warning"
    elif type == "e":
        print(ERR, msg)
        gui_type = "error"
    else:
        print(GIN, msg)
        gui_type = "info"
    
    # GUI output if available
    if _gui_instance and hasattr(_gui_instance, 'log_message'):
        try:
            # Check if GUI is still alive
            if hasattr(_gui_instance, '_gui_destroyed'):
                if not _gui_instance._gui_destroyed:
                    _gui_instance.log_message(msg, gui_type)
            else:
                _gui_instance.log_message(msg, gui_type)
        except Exception:
            # Silently ignore GUI logging errors during shutdown
            pass
