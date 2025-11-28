import os
import json
import argparse
from dotenv import load_dotenv
from app.utils.qdrant import Qdrant_AI_Search

load_dotenv(override=True)
    
def main(args: argparse.Namespace) -> None:
    qdrant = Qdrant_AI_Search(args.name, recreate=args.recreate)

    if args.upsert_pdf:
        with open(args.json_path, "r", encoding="utf-8") as f:
            textJson = json.load(f)

        pdf_basename:str = os.path.basename(args.json_path)
        pdf_name, _, _ = pdf_basename.rpartition(".")
        
        qdrant.upsert_json(textJson, pdf_name)

        
    elif args.upsert_workflow:
        with open(args.json_path, "r", encoding="utf-8") as f:
            textJson = json.load(f)

        qdrant.upsert_workflow(textJson)

    if args.search != "":
        filters = {}
        results = qdrant.retrival(args.search, filters)
        print("\n搜尋字串:", args.search)
        
        
        for r in results:
            print("-"*30)
            point_type = r.get("type")
            if point_type == "page" or point_type == "image":
                print("pdf name:", r.get("pdf_name"))
                print("page name:", r.get("page_name"))
                print("type:", point_type)
                print("content:\n", r.get("content"))
            elif point_type == "workflows":
                print("doc name:", r.get("doc_name"))
                print("workflow id:", r.get("workflow_id"))
                print(r.get("steps"))
            else:
                print("Undefine type:", point_type)
                print(r)

def parse_args() -> argparse.Namespace:
    json_path = "/home/r300LDI/463489_Andy/Datasheet_LDC/output/saved/0805/INPREX_34_page.json"
    search_str = "這是一個感電注意標籤的圖片。標籤的上方有一個黃色背景的三角形警告標誌"

    parser = argparse.ArgumentParser(description="Datasheet 處理")
    parser.add_argument("--name", type=str, required=True, help="輸入 collection name")
    parser.add_argument("--recreate", action="store_true", help="是否重新建立 Collection")
    parser.add_argument("--upsert_pdf", action="store_true", help="是否上傳 json 內容")
    parser.add_argument("--upsert_workflow", action="store_true", help="是否上傳 json 內容")
    parser.add_argument("--json_path", type=str, default=json_path, help="輸入 json 路徑")
    parser.add_argument("--search", type=str, default="", help="輸入 要搜尋的字串")
    


    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)