import os
import logging
from datetime import datetime

class SingletonLogger:
    _logger: logging.Logger | None = None  # 單例 logger 實例

    @staticmethod
    def get_logger(name: str = "LDI_Datasheet", path: str = "logs") -> logging.Logger:
        if SingletonLogger._logger:
            return SingletonLogger._logger  # 若已初始化就直接回傳

        # 動態建立檔名：KM_yymmdd_hhmmss.log
        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        filename = f"KM_{timestamp}.log"

        # 初始化 logger
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)

        if not logger.handlers:  # 避免重複加 handler
            os.makedirs(path, exist_ok=True)
            file_handler = logging.FileHandler(os.path.join(path, filename), encoding="utf-8")
            file_handler.setLevel(logging.DEBUG)

            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.DEBUG)

            formatter = logging.Formatter('%(asctime)s, %(name)s, %(levelname)s, %(message)s')
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)

            logger.addHandler(file_handler)
            logger.addHandler(console_handler)

        SingletonLogger._logger = logger
        return logger