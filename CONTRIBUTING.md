# MalChronos 版本管理

## 從需求到合併

1. 從最新的 `main` 建立短期分支。分支名稱描述目的，例如 `fix/utc-ordering`、`test/cohort-boundaries`。
2. 使用 `git add -p` 挑選同一目的的變更。新檔案先用 `git add <path>` 加入。用 `git diff --cached` 確認內容，並執行 `git diff --cached --check`。
3. 將修正與對應的回歸測試一起提交。若同時更新獨立的報告、工具或 CI，拆成可分別審查和還原的提交。
4. 執行 `python3 -m unittest -v`。提交研究結果時附資料來源、切分、種子及指標差異，勿上傳逐筆資料或權重。
5. 推送分支，建立以 `main` 為目標的 PR。說明動機、變更與驗證結果。確認 Tests 與 Commit policy 通過，再合併並同步本機分支。

## 提交訊息

採用 Conventional Commits，專案另要求 scope。PR 標題使用相同格式。

```text
fix(data): sort timestamps in UTC before deduplication

Offsets can reverse chronological order when compared as strings.
Keep the earliest observation and test the month boundary.
```

- 標題格式為 `type(scope): summary`，最多 72 個字元，結尾省略句點。英文用動詞原形開頭，也可使用中文。
- 類型可用 `feat`、`fix`、`docs`、`test`、`refactor`、`perf`、`build`、`ci`、`chore`、`style`、`revert`。
- scope 用小寫英文與數字，可用連字號分詞，例如 `data`、`evaluation`、`vision`、`report`、`git`。不相容變更使用 `feat(report)!: ...`，在內文說明遷移方法。
- 標題與內文間空一行。優先交代改動原因及可驗證的影響。有相關議題時可在末尾加入 `Refs #123` 或 `Closes #123`，只引用真實議題。
- 合併提交由 Git 管理。使用 squash 時，確認合併標題同樣符合格式。請勿為排版重寫已公開的主分支歷史。

## 在本機啟用檢查

需要 Python 3。先檢查 `git config --get core.hooksPath` 和既有 Git hooks，若已有自訂設定，將檢查整合到現有流程。無自訂設定時可在專案根目錄執行以下指令。

```sh
git config --local core.hooksPath .githooks
python3 -m unittest test_commits -v
```

設定只影響這份 checkout，可用 `git config --local --unset core.hooksPath` 移除。GitHub Actions 會檢查 PR 標題、分支新增的非合併提交，以及推入 main 的新提交。既有歷史保留原樣。
