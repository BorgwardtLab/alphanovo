from colorama import just_fix_windows_console, Fore, Style
import logging

class Step:
    def __init__(self, dataset):
        self.dataset = dataset

    def __str__(self):
        return self.__class__.__name__

    def __call__(self):
        logging.info(f"")
        logging.info(f"⚙️ Running step: {Style.BRIGHT}{Fore.GREEN}{self}{Style.RESET_ALL}")
        if self.validate():
            logging.info(f"   validation {Style.BRIGHT}{Fore.GREEN}successful{Style.RESET_ALL}.")
        else:
            logging.error(f"   validation {Style.BRIGHT}{Fore.RED}failed{Style.RESET_ALL}.")

        self.run()

    def validate(self):
        raise NotImplementedError("Validate method not implemented")

    def run(self):
        raise NotImplementedError("Run method not implemented")