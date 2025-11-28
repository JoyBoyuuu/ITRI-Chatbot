import os
import sys
import inspect
from dotenv import load_dotenv

from app.utils.logger import SingletonLogger
import app.interface_builder as ib
from app.ui import ITRI_UI

if __name__ == "__main__":
    log = SingletonLogger.get_logger()

    load_dotenv(override=True)

    # ── 決定 ROOT_DIR：優先 .env，其次用 main.py 的上層資料夾 ──
    ROOT_DIR = os.getenv("ROOT_DIR")
    if not ROOT_DIR:
        ROOT_DIR = os.path.abspath(os.path.dirname(__file__))

    # 讓 app/* 可被匯入
    if ROOT_DIR not in sys.path:
        sys.path.insert(0, ROOT_DIR)

    # 診斷輸出
    print("[MAIN] ROOT_DIR:", ROOT_DIR, flush=True)
    print("[MAIN] interface_builder module file:", getattr(ib, "__file__", None), flush=True)
    try:
        print("[MAIN] build_full_interface from:", inspect.getsourcefile(ib.build_full_interface), flush=True)
    except Exception as e:
        print("[MAIN] cannot locate build_full_interface:", e, flush=True)

    # 啟動 UI
    ui = ITRI_UI(ROOT_DIR)
    demo = ui.build_interface()

    # allowed_paths：採用 ui.apply_dataset() 準備好的，並確保把 ROOT_DIR 也加入
    allowed_paths = set(getattr(ui, "allowed_paths", []) or [])
    allowed_paths.add(ROOT_DIR)
    allowed_paths = sorted(allowed_paths)

    try:
        demo.queue().launch(
            server_name="0.0.0.0",
            server_port=int(os.getenv("GRADIO_PORT", "7860")),
            allowed_paths=allowed_paths,   # ★ 關鍵：允許直接回傳本機圖片路徑
            share=False,
        )
    except Exception as e:
        log.error(f"Error when starting server: {e}")
    finally:
        log.info("Server closed")
