# AutoCCM：IoTtalk 程式碼生成服務

AutoCCM 透過大型語言模型生成、測試與修正 IoTtalk 的 Python 函式，並以 **MCP（stdio）** 提供服務：

1. **Device Feature（IDF / ODF）**：（可選）搜尋硬體資料 → 生成單一函式 → 依驗證錯誤修正。
2. **Join Function（JF）**：生成 → 在受限子程序測試 → 依 `runtime_error` 或 `misleading_behavior` 修正。

## 結構

```text
autoccm/
├── mcp_server.py      # MCP server 入口（stdio）
├── tools/             # 六個 MCP tools
├── contracts.py       # 輸入／輸出契約與大小限制
├── services.py        # 六項業務流程，與 MCP 無關
├── runtime.py         # server 程序共用狀態（設定、LLM client、歷程）
├── config.py          # 環境變數設定
├── llm_client.py      # BaseLLMClient、OpenAIClient
├── prompts.py         # Prompt 樣板與 structured output schema
├── prompt_builder.py  # 由請求與歷程組裝 messages
├── parsers.py         # 模型輸出解析與 AST 契約檢查
├── storage.py         # workflow 隔離的記憶體歷程
├── executor.py        # JF 測試的父程序端
└── jf_sandbox.py      # JF 測試的受限子程序
DMF/                   # 既有 UI 原型，不屬於 package
tests/
```

## 安裝與執行

需要 Python 3.11 以上。

```bash
pip install -e '.[dev]'
OPENAI_API_KEY_FILE=/run/secrets/openai autoccm-mcp   # 或 python -m autoccm.mcp_server
python -m pytest
```

沒有金鑰時 server 仍可啟動並列出 tools；需要模型的呼叫會回傳 `llm_unavailable`。

| 環境變數 | 預設值 | 說明 |
|---|---|---|
| `OPENAI_API_KEY` 或 `OPENAI_API_KEY_FILE` | - | OpenAI 金鑰，兩者只能設定一個 |
| `OPENAI_MODEL` | `gpt-5.1` | 模型名稱 |
| `OPENAI_BASE_URL` | OpenAI 官方端點 | 相容 Responses API 的端點 |
| `AUTOCCM_LLM_TIMEOUT_SECONDS` | `90` | 單次模型請求逾時 |
| `AUTOCCM_LLM_MAX_RETRIES` | `1` | SDK 傳輸層重試次數 |
| `AUTOCCM_ALLOW_WEB_SEARCH` | `false` | 是否允許網路搜尋 |

## MCP Tools

| Tool | 功能 |
|---|---|
| `autoccm_search_device_urls` | 搜尋硬體函式庫範例或規格書網址 |
| `autoccm_generate_device_code` | 生成 IDF／ODF 函式 |
| `autoccm_fix_device_code` | 依驗證錯誤修正 IDF／ODF 函式 |
| `autoccm_generate_join_function` | 生成 JF |
| `autoccm_test_join_function` | 測試 JF |
| `autoccm_fix_join_function` | 依測試結果修正 JF |

生成請求範例：

```json
{
  "workflow_id": "wf-1",
  "model": "Sensor",
  "feature": {
    "name": "Temperature-I",
    "kind": "IDF",
    "function_name": "Temperature_I",
    "parameters": [{"type": "float", "min": 0, "max": 100, "unit": "C"}]
  },
  "behavior": "每次讀取攝氏溫度並回傳浮點數",
  "references": [{"id": "ref-1", "title": "規格摘要", "content": "..."}],
  "allow_web_search": false
}
```

成功時回傳 `generation_id`、`function_source`、`module_imports`、`python_packages` 與
`missing_connection_info`；修正時傳入**最新**的 `generation_id` 與錯誤訊息。
可預期的失敗以 `success: false` 與 `error_code` 表示：

| `error_code` | 意義 |
|---|---|
| `generation_invalid` | 模型有回應，但不符合函式契約 |
| `invalid_behavior` | 此 feature 無法執行要求的行為 |
| `llm_unavailable` | 模型服務、金鑰或設定失敗 |
| `history_not_found` | `generation_id` 不屬於此 workflow／model／feature，或不是最新 |
| `search_not_authorized` | 未獲授權即要求搜尋 |
| `search_empty` | 沒有找到來源 |

## 行為與限制

- **函式契約**：`target` 目前只有 `python/v1`。IDF 無參數，ODF 只有 `data`；每次只回傳一個同步函式，import 分開回傳。單位未知時以 `null` 表示，不推測。
- **回傳的程式碼不可信任**：呼叫端必須自行驗證，且不得未經核准就安裝 `python_packages`。
- **網路搜尋**：server 設定與請求都允許時才會啟用。`source_urls` 也需要相同授權。
- **歷程**：只存在記憶體，依 workflow、model 與 feature 隔離；閒置一小時或 server 結束即清除，不寫入檔案。請求以 `store: false` 送出。
- **JF 測試**：在獨立子程序執行，不繼承環境變數，限制 CPU、記憶體與檔案大小，並以 audit hook 阻擋網路、子程序與檔案存取。這能攔截錯誤與一般誤用，但不是對抗惡意程式碼的安全邊界；server 仍應在無特權的容器內執行。

## 擴充其他模型

繼承 `BaseLLMClient` 並實作 `generate()`，回傳 `LLMResponse`，模型呼叫失敗時引發
`LLMUnavailableError`；再於 `create_llm_client()` 註冊 provider。
