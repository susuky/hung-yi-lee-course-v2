# Diffusion 2023 直播補充：網頁指南應用

日期：2026-11-13

實際執行：
- `npx.cmd modern-web-guidance search "responsive accessible tables figure captions keyboard"`
- `npx.cmd modern-web-guidance retrieve responsive-table`
- `npx.cmd modern-web-guidance retrieve accessibility`

已完整讀 responsive-table 指南與 accessibility 指南 587 行；後者 CLI 存入暫存檔後，以 Python 分六段讀完。

本篇沿用網站既有結構。數值表使用 table、caption、thead、tbody、th scope；寬表包在既有 table-scroll，region 具 aria-label 與 tabindex=0，供鍵盤捲動。圖片使用 figure/figcaption、具體 alt、可開原圖的連結，原影片連結附精確時點。科學圖旁列出同一組解析數字，讀者可由表格取得圖中關係。圖片標示本身尺寸與 lazy loading；不新增互動控制或共用 CSS。

預定由 root 在整合後檢視實際頁面與鍵盤操作。作者已逐張閱讀所有採用原幀及數值圖，詳細名單記入本篇來源閱讀紀錄。
