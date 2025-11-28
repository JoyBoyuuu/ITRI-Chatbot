# LOI / AOI Chatbot

## Qdrant DB 測試
1. 連接 Qdrant 介面測試: `localhost:6333/dashboard`
2. 若連接不上，請先使用 Datasheet_LDC(Datasheet_LDI) 那個 repo 中的步驟建立 Qdrant DB

---

## Gradio 介面
### Set up environment
1. 回到專案根目錄，輸入以下指令
```bash
conda create -n LDI python=3.10
conda activate LDI
pip install -r requirements.txt
```
2. 修改 `./detectee/.env/` 以下部分
```
ROOT_DIR = "此專案根目錄"
collection_name = "Qdrant DB collection name"
```
3. 如果出現 numpy/pandas 的報錯，試試以下兩行
```bash
conda remove numpy pandas --force
conda install -c conda-forge numpy=1.24.4 pandas=1.5.3
```

### Run
1. 執行以下指令
```bash
conda activate LDI
python main.py
```
2. 連線至 `localhost:7860`

---

## Qdrant 上傳
### 上傳 pdf datasheet (已傳換為 json)
```bash
conda activate LDI
python run_qdrant.py --name "collection名稱" --upsert_pdf --json_path "要上傳的json路徑"
```
### 上傳 workflow (已轉換為 json)
```bash
conda activate LDI
python run_qdrant.py --name "collection名稱" --upsert_workflow --json_path "要上傳的json路徑"
```